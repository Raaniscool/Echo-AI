"""Small CPU-friendly training utilities and command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from .data import encode_text, sample_batch
from .model import NeuralFieldLM


def train_steps(
    model: NeuralFieldLM,
    text: str,
    *,
    steps: int = 100,
    batch_size: int = 8,
    sequence_length: int = 64,
    learning_rate: float = 3e-3,
    seed: int = 1234,
) -> list[float]:
    """Train on random contiguous windows; returns per-step scalar losses."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    data = encode_text(text).to(next(model.parameters()).device)
    if data.numel() < sequence_length + 1:
        raise ValueError("training text is too short for the requested sequence_length")

    generator = torch.Generator(device=data.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    losses: list[float] = []
    for _ in range(steps):
        inputs, targets = sample_batch(data, batch_size, sequence_length, generator=generator)
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), targets.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if any(not torch.isfinite(gradient).all() for gradient in gradients):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite gradient; optimizer step was skipped")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def save_checkpoint(model: NeuralFieldLM, path: str | Path, *, step: int = 0) -> None:
    """Save model configuration and weights."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "step": int(step),
        "config": {
            "vocab_size": model.vocab_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "num_concepts": model.num_concepts,
            "top_k": model.top_k,
        },
        "model_state": model.state_dict(),
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> tuple[NeuralFieldLM, int]:
    """Load a checkpoint created by save_checkpoint."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("unsupported or invalid ECHO checkpoint")
    config = payload.get("config")
    state = payload.get("model_state")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("checkpoint is missing model configuration or weights")
    model = NeuralFieldLM(**config).to(map_location)
    model.load_state_dict(state, strict=True)
    return model, int(payload.get("step", 0))


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the ECHO byte-level neural field on a UTF-8 text file.")
    parser.add_argument("text_file", type=Path, help="UTF-8 training text file")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/echo-v0.1.pt"))
    args = parser.parse_args(argv)
    if not args.text_file.is_file():
        parser.error(f"text file does not exist: {args.text_file}")
    text = args.text_file.read_text(encoding="utf-8")
    model = NeuralFieldLM()
    losses = train_steps(
        model, text, steps=args.steps, batch_size=args.batch_size,
        sequence_length=args.sequence_length, learning_rate=args.learning_rate,
    )
    save_checkpoint(model, args.checkpoint, step=args.steps)
    print(f"Initial loss: {losses[0]:.4f}")
    print(f"Final loss:   {losses[-1]:.4f}")
    print(f"Checkpoint:   {args.checkpoint}")


if __name__ == "__main__":
    main()
