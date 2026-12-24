"""Controlled component ablations for ECHO against its GRU baseline."""
from __future__ import annotations
import argparse
import json
import random
import statistics
import time
from pathlib import Path
import torch
from .baseline import ByteGRULM, count_parameters
from .experiment import evaluate_loss, train_model

def run_ablation(train_text: str, validation_text: str, *, seeds: list[int],
                 steps: int = 250, batch_size: int = 8, sequence_length: int = 64) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if not train_text.strip() or not validation_text.strip():
        raise ValueError("training and validation text must be non-empty")
    factories = {
        "full_echo": lambda: __import__("echo.model", fromlist=["NeuralFieldLM"]).NeuralFieldLM(),
        "no_relationships": lambda: __import__("echo.model", fromlist=["NeuralFieldLM"]).NeuralFieldLM(use_relationships=False),
        "no_concept_slots": lambda: __import__("echo.model", fromlist=["NeuralFieldLM"]).NeuralFieldLM(use_concepts=False, use_relationships=False),
        "gru_baseline": lambda: ByteGRULM(),
    }
    records = []
    for seed in seeds:
        row = {"seed": seed, "models": {}}
        for name, factory in factories.items():
            torch.manual_seed(seed)
            random.seed(seed)
            model = factory()
            active_params = count_parameters(model)
            losses, seconds = train_model(model, train_text, steps=steps, batch_size=batch_size,
                                          sequence_length=sequence_length, learning_rate=3e-3, seed=seed)
            validation = evaluate_loss(model, validation_text, sequence_length=sequence_length)
            row["models"][name] = {
                "trainable_parameters": active_params,
                "final_train_loss": losses[-1],
                "validation_cross_entropy": validation,
                "training_seconds": seconds,
            }
        records.append(row)
    summary = {}
    for name in factories:
        for metric in ("validation_cross_entropy", "final_train_loss", "training_seconds", "trainable_parameters"):
            values = [float(item["models"][name][metric]) for item in records]
            summary.setdefault(name, {})[metric] = {
                "mean": statistics.mean(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "values": values,
            }
    summary["seed_count"] = len(seeds)
    summary["seeds"] = seeds
    summary["controls"] = {"steps": steps, "batch_size": batch_size, "sequence_length": sequence_length,
                           "learning_rate": 0.003, "optimizer": "AdamW",
                           "paired_initialization_and_sampling_seeds": True}
    return {"runs": records, "summary": summary}

def main() -> None:
    parser = argparse.ArgumentParser(description="Run ECHO component ablations on Alice and Wizard of Oz.")
    parser.add_argument("--alice-train", type=Path, required=True)
    parser.add_argument("--alice-validation", type=Path, required=True)
    parser.add_argument("--oz-train", type=Path, required=True)
    parser.add_argument("--oz-validation", type=Path, required=True)
    parser.add_argument("--seeds", default="101,202,303,404,505")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("results/ablation-results.json"))
    args = parser.parse_args()
    paths = (args.alice_train, args.alice_validation, args.oz_train, args.oz_validation)
    if any(not path.is_file() for path in paths):
        parser.error("all four corpus paths must exist")
    try:
        seeds = [int(value.strip()) for value in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    results = {}
    for corpus, train_path, validation_path in (
        ("alice", args.alice_train, args.alice_validation),
        ("wizard_of_oz", args.oz_train, args.oz_validation),
    ):
        results[corpus] = run_ablation(
            train_path.read_text(encoding="utf-8"), validation_path.read_text(encoding="utf-8"),
            seeds=seeds, steps=args.steps, batch_size=args.batch_size,
            sequence_length=args.sequence_length,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
