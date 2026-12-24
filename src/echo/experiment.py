"""Reproducible ECHO-vs-GRU experiments with multi-seed reporting."""
from __future__ import annotations
import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from .baseline import ByteGRULM, count_parameters
from .data import encode_text, sample_batch
from .model import NeuralFieldLM

def split_documents(text: str, validation_fraction: float = 0.2) -> tuple[str, str]:
    """Split blank-line-delimited documents, holding out the final passages."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    documents = [part.strip() for part in re.split(r"\n[ \t]*\n", normalized) if part.strip()]
    if len(documents) < 2:
        raise ValueError("text must contain at least two documents separated by blank lines")
    count = max(1, round(len(documents) * validation_fraction))
    count = min(count, len(documents) - 1)
    return "\n\n".join(documents[:-count]), "\n\n".join(documents[-count:])

def evaluate_loss(model: nn.Module, text: str, *, sequence_length: int = 64) -> float:
    """Compute deterministic mean next-byte cross-entropy over all validation bytes."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    data = encode_text(text).to(next(model.parameters()).device)
    if data.numel() < 2:
        raise ValueError("evaluation text must contain at least two bytes")
    model.eval()
    total_loss, total_tokens = 0.0, 0
    state = None
    with torch.no_grad():
        for start in range(0, data.numel() - 1, sequence_length):
            x = data[start:min(start + sequence_length, data.numel() - 1)].unsqueeze(0)
            y = data[start + 1:start + 1 + x.shape[1]].unsqueeze(0)
            logits, state, _ = model(x, state)
            total_loss += float(F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1), reduction="sum"))
            total_tokens += y.numel()
    return total_loss / total_tokens

def train_model(model: nn.Module, text: str, *, steps: int, batch_size: int,
                sequence_length: int, learning_rate: float, seed: int) -> tuple[list[float], float]:
    """Train either architecture using the same seeded byte-window procedure."""
    if min(steps, batch_size, sequence_length) <= 0 or learning_rate <= 0:
        raise ValueError("steps, batch_size, sequence_length, and learning_rate must be positive")
    data = encode_text(text).to(next(model.parameters()).device)
    if data.numel() < sequence_length + 1:
        raise ValueError("training text is too short for the requested sequence_length")
    generator = torch.Generator(device=data.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses = []
    model.train()
    started = time.perf_counter()
    for _ in range(steps):
        x, y = sample_batch(data, batch_size, sequence_length, generator=generator)
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if any(not torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError("non-finite gradient")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses, time.perf_counter() - started

def run_comparison(text: str, *, validation_text: str | None = None, steps: int = 200,
                   batch_size: int = 8, sequence_length: int = 64,
                   learning_rate: float = 3e-3, seed: int = 1234,
                   seeds: list[int] | None = None,
                   validation_fraction: float = 0.2) -> dict:
    """Run paired architecture comparisons across one or more reproducible seeds."""
    if validation_text is None:
        train_text, validation_text = split_documents(text, validation_fraction)
    else:
        train_text = text.strip()
        validation_text = validation_text.strip()
        if not train_text or not validation_text:
            raise ValueError("training and validation text must both be non-empty")
    chosen_seeds = list(seeds) if seeds is not None else [seed]
    if not chosen_seeds or len(set(chosen_seeds)) != len(chosen_seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    runs = []
    for run_seed in chosen_seeds:
        run = {"seed": run_seed}
        for name, constructor in (("echo", NeuralFieldLM), ("gru", ByteGRULM)):
            torch.manual_seed(run_seed)
            random.seed(run_seed)
            model = constructor()
            losses, seconds = train_model(model, train_text, steps=steps, batch_size=batch_size,
                                          sequence_length=sequence_length, learning_rate=learning_rate,
                                          seed=run_seed)
            run[name] = {
                "parameters": count_parameters(model),
                "initial_train_loss": losses[0],
                "final_train_loss": losses[-1],
                "validation_cross_entropy": evaluate_loss(model, validation_text, sequence_length=sequence_length),
                "training_seconds": seconds,
                "steps": steps,
                "training_tokens_per_step": batch_size * sequence_length,
            }
        run["parameter_difference_percent"] = (
            100.0 * abs(run["echo"]["parameters"] - run["gru"]["parameters"])
            / max(run["echo"]["parameters"], run["gru"]["parameters"])
        )
        runs.append(run)

    def stats(model_name: str, metric: str) -> dict:
        values = [float(run[model_name][metric]) for run in runs]
        return {"mean": statistics.mean(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "values": values}

    summary = {
        name: {
            "parameters": runs[0][name]["parameters"],
            "validation_cross_entropy": stats(name, "validation_cross_entropy"),
            "final_train_loss": stats(name, "final_train_loss"),
            "training_seconds": stats(name, "training_seconds"),
        }
        for name in ("echo", "gru")
    }
    summary["validation_metric"] = "mean byte-level cross-entropy (nats per byte)"
    summary["seed_count"] = len(chosen_seeds)
    summary["seeds"] = chosen_seeds
    summary["parameter_difference_percent"] = runs[0]["parameter_difference_percent"]
    summary["train_bytes"] = len(encode_text(train_text))
    summary["validation_bytes"] = len(encode_text(validation_text))
    if len(runs) == 1:
        result = dict(runs[0])
        result["comparison"] = summary
        return result
    return {"runs": runs, "summary": summary}

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ECHO against a plain byte-level GRU baseline.")
    parser.add_argument("text_file", type=Path, help="training text, or all documents when no validation file is given")
    parser.add_argument("--validation-file", type=Path, help="separate held-out validation text file")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--seeds", type=str, help="comma-separated independent seeds, e.g. 101,202,303,404,505")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=Path("comparison-results.json"))
    args = parser.parse_args()
    if not args.text_file.is_file():
        parser.error(f"text file does not exist: {args.text_file}")
    if args.validation_file is not None and not args.validation_file.is_file():
        parser.error(f"validation file does not exist: {args.validation_file}")
    try:
        seeds = [int(item.strip()) for item in args.seeds.split(",")] if args.seeds else None
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    results = run_comparison(
        args.text_file.read_text(encoding="utf-8"),
        validation_text=args.validation_file.read_text(encoding="utf-8") if args.validation_file else None,
        steps=args.steps, batch_size=args.batch_size, sequence_length=args.sequence_length,
        learning_rate=args.learning_rate, seed=args.seed, seeds=seeds,
        validation_fraction=args.validation_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
