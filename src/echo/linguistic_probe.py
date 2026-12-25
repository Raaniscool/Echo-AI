"""Frozen linear probes for next-byte linguistic surface categories."""
from __future__ import annotations
import argparse
import json
import random
import statistics
import string
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .data import encode_text
from .experiment import train_model
from .model import NeuralFieldLM

CLASS_NAMES = ("whitespace", "punctuation", "digit", "uppercase", "lowercase", "other_ascii", "non_ascii")
PUNCTUATION = set(string.punctuation.encode("ascii"))


def byte_class(value: int) -> int:
    if value in (9, 10, 11, 12, 13, 32):
        return 0
    if value in PUNCTUATION:
        return 1
    if 48 <= value <= 57:
        return 2
    if 65 <= value <= 90:
        return 3
    if 97 <= value <= 122:
        return 4
    if value < 128:
        return 5
    return 6


def extract_representations(model: NeuralFieldLM, text: str, *, sequence_length: int = 128,
                             max_examples: int = 24000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Collect sampled frozen features while still processing every byte sequentially."""
    if sequence_length <= 0 or max_examples <= 0:
        raise ValueError("sequence_length and max_examples must be positive")
    data = encode_text(text).to(next(model.parameters()).device)
    if data.numel() < 2:
        raise ValueError("text must contain at least two UTF-8 bytes")
    inputs, targets = data[:-1], data[1:]
    count = inputs.numel()
    if count > max_examples:
        generator = torch.Generator().manual_seed(seed)
        chosen = torch.randperm(count, generator=generator)[:max_examples].sort().values.tolist()
    else:
        chosen = list(range(count))
    model.eval()
    state = None
    concepts, hidden, selected_inputs, selected_targets = [], [], [], []
    cursor = 0
    with torch.no_grad():
        for start in range(0, count, sequence_length):
            stop = min(start + sequence_length, count)
            x = inputs[start:stop].unsqueeze(0)
            _, state, activations, states = model.forward_with_representations(x, state)
            local = []
            while cursor < len(chosen) and chosen[cursor] < stop:
                local.append(chosen[cursor] - start)
                cursor += 1
            if local:
                index = torch.tensor(local, dtype=torch.long)
                concepts.append(activations.squeeze(0).cpu().index_select(0, index))
                hidden.append(states.squeeze(0).cpu().index_select(0, index))
                selected_inputs.append(inputs[start:stop].cpu().index_select(0, index))
                selected_targets.append(targets[start:stop].cpu().index_select(0, index))
    sampled_inputs = torch.cat(selected_inputs)
    sampled_targets = torch.cat(selected_targets)
    return {
        "concept_slots": torch.cat(concepts),
        "recurrent_state": torch.cat(hidden),
        "byte_identity": F.one_hot(sampled_inputs, num_classes=256).float(),
        "labels": torch.tensor([byte_class(int(value)) for value in sampled_targets.tolist()], dtype=torch.long),
    }

def _metrics(predictions: torch.Tensor, labels: torch.Tensor) -> dict:
    accuracy = float((predictions == labels).float().mean())
    recalls, f1s, present = [], [], []
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        truth = labels == index
        predicted = predictions == index
        support = int(truth.sum())
        if support == 0:
            continue
        tp = int((truth & predicted).sum())
        fp = int((~truth & predicted).sum())
        fn = support - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)
        present.append(name)
        per_class[name] = {"support": support, "precision": precision, "recall": recall, "f1": f1}
    return {
        "accuracy": accuracy,
        "balanced_accuracy": statistics.mean(recalls) if recalls else 0.0,
        "macro_f1": statistics.mean(f1s) if f1s else 0.0,
        "per_class": per_class,
    }


def fit_linear_probe(train_x: torch.Tensor, train_y: torch.Tensor, validation_x: torch.Tensor,
                     validation_y: torch.Tensor, *, seed: int, epochs: int = 20) -> dict:
    """Fit a regularized-by-early-stopping linear classifier on frozen features."""
    if train_x.ndim != 2 or validation_x.ndim != 2 or train_x.shape[1] != validation_x.shape[1]:
        raise ValueError("probe features must be compatible 2-D tensors")
    if train_x.shape[0] != train_y.numel() or validation_x.shape[0] != validation_y.numel():
        raise ValueError("feature and label counts must match")
    if train_x.shape[0] < 2 or validation_x.shape[0] < 1 or epochs <= 0:
        raise ValueError("probe datasets and epochs must be non-empty")
    mean = train_x.mean(0, keepdim=True)
    scale = train_x.std(0, unbiased=False, keepdim=True).clamp_min(1e-4)
    x_train = ((train_x - mean) / scale).float()
    x_validation = ((validation_x - mean) / scale).float()
    counts = torch.bincount(train_y, minlength=len(CLASS_NAMES)).float()
    weights = counts.sum() / (len(CLASS_NAMES) * counts.clamp_min(1.0))
    torch.manual_seed(seed)
    classifier = nn.Linear(train_x.shape[1], len(CLASS_NAMES))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.02, weight_decay=1e-3)
    generator = torch.Generator().manual_seed(seed + 9001)
    batch_size = 1024
    classifier.train()
    for _ in range(epochs):
        order = torch.randperm(x_train.shape[0], generator=generator)
        for start in range(0, order.numel(), batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(x_train[indices])
            loss = F.cross_entropy(logits, train_y[indices], weight=weights)
            loss.backward()
            optimizer.step()
    classifier.eval()
    with torch.no_grad():
        predictions = classifier(x_validation).argmax(-1)
    return _metrics(predictions, validation_y)


def run_linguistic_probe(train_text: str, validation_text: str, *, seeds: list[int],
                         steps: int = 250, batch_size: int = 8, sequence_length: int = 64,
                         max_train_examples: int = 24000, max_validation_examples: int = 12000,
                         probe_epochs: int = 20) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if not train_text.strip() or not validation_text.strip():
        raise ValueError("training and validation text must be non-empty")
    if min(steps, batch_size, sequence_length, max_train_examples, max_validation_examples, probe_epochs) <= 0:
        raise ValueError("all training, sampling, and probe settings must be positive")
    records = []
    for seed in seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        model = NeuralFieldLM()
        _, training_seconds = train_model(model, train_text, steps=steps, batch_size=batch_size,
            sequence_length=sequence_length, learning_rate=3e-3, seed=seed)
        train_features = extract_representations(
            model, train_text, max_examples=max_train_examples, seed=seed
        )
        validation_features = extract_representations(
            model, validation_text, max_examples=max_validation_examples, seed=seed + 1
        )
        y_train, y_validation = train_features["labels"], validation_features["labels"]
        class_counts = {
            "train": {name: int((y_train == index).sum()) for index, name in enumerate(CLASS_NAMES)},
            "validation": {name: int((y_validation == index).sum()) for index, name in enumerate(CLASS_NAMES)},
        }
        majority = int(torch.bincount(y_train, minlength=len(CLASS_NAMES)).argmax())
        majority_predictions = torch.full_like(y_validation, majority)
        results = {"majority_class_baseline": _metrics(majority_predictions, y_validation)}
        for name, feature_keys in (
            ("concept_slots", ("concept_slots",)),
            ("recurrent_state", ("recurrent_state",)),
            ("concepts_plus_state", ("concept_slots", "recurrent_state")),
            ("current_byte_identity", ("byte_identity",)),
        ):
            x_train = torch.cat([train_features[key] for key in feature_keys], dim=1)
            x_validation = torch.cat([validation_features[key] for key in feature_keys], dim=1)
            results[name] = fit_linear_probe(x_train, y_train, x_validation, y_validation,
                                             seed=seed, epochs=probe_epochs)
        records.append({
            "seed": seed,
            "echo_training_seconds": training_seconds,
            "train_examples": int(y_train.numel()),
            "validation_examples": int(y_validation.numel()),
            "class_counts": class_counts,
            "metrics": results,
        })
    summaries = {}
    metric_names = ("accuracy", "balanced_accuracy", "macro_f1")
    for feature_name in records[0]["metrics"]:
        summaries[feature_name] = {}
        for metric in metric_names:
            values = [row["metrics"][feature_name][metric] for row in records]
            summaries[feature_name][metric] = {
                "mean": statistics.mean(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "per_seed": values,
            }
    return {
        "runs": records,
        "summary": summaries,
        "classes": list(CLASS_NAMES),
        "controls": {
            "seeds": seeds, "echo_steps": steps, "echo_optimizer": "AdamW",
            "echo_learning_rate": 0.003, "probe": "frozen-feature linear classifier",
            "probe_optimizer": "AdamW", "probe_learning_rate": 0.02,
            "probe_epochs": probe_epochs, "max_train_examples": max_train_examples,
            "max_validation_examples": max_validation_examples,
            "target": "category of the next UTF-8 byte after the current input byte",
            "state_handling": "recurrent state carried sequentially across chunks; reset at each split",
        },
        "interpretation_notes": [
            "These are surface-byte categories, not part-of-speech or semantic labels.",
            "The current-byte identity baseline controls for information directly available in the input byte.",
            "The probe is trained after ECHO and cannot update ECHO weights.",
            "High probe scores show decodable information, not that ECHO causally uses it.",
            "The majority baseline exposes class-imbalance effects; macro-F1 and balanced accuracy complement accuracy.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe linguistic surface information in frozen ECHO representations.")
    parser.add_argument("--alice-train", type=Path, required=True)
    parser.add_argument("--alice-validation", type=Path, required=True)
    parser.add_argument("--oz-train", type=Path, required=True)
    parser.add_argument("--oz-validation", type=Path, required=True)
    parser.add_argument("--darwin-train", type=Path, required=True)
    parser.add_argument("--darwin-validation", type=Path, required=True)
    parser.add_argument("--seeds", default="101,202,303,404,505")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--probe-epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results/linguistic-probe-results.json"))
    args = parser.parse_args()
    paths = (args.alice_train, args.alice_validation, args.oz_train, args.oz_validation,
             args.darwin_train, args.darwin_validation)
    if any(not path.is_file() for path in paths):
        parser.error("all six corpus paths must exist")
    try:
        seeds = [int(value.strip()) for value in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    results = {}
    for corpus, train_path, validation_path in (
        ("alice", args.alice_train, args.alice_validation),
        ("wizard_of_oz", args.oz_train, args.oz_validation),
        ("origin_of_species", args.darwin_train, args.darwin_validation),
    ):
        results[corpus] = run_linguistic_probe(
            train_path.read_text(encoding="utf-8"), validation_path.read_text(encoding="utf-8"),
            seeds=seeds, steps=args.steps, batch_size=args.batch_size,
            sequence_length=args.sequence_length, probe_epochs=args.probe_epochs,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
