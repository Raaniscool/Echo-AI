"""Command-line benchmark runner."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np

from .data import make_train_test
from .models import MODEL_FACTORIES


def run_benchmark(*, task="endpoint_sum", train_size=2000, test_size=600,
                  seed=42, model_names=None):
    x_train, y_train, x_test, y_test = make_train_test(
        train_size, test_size, seed=seed, task=task
    )
    selected = model_names or list(MODEL_FACTORIES)
    rows = []
    for name in selected:
        if name not in MODEL_FACTORIES:
            raise ValueError(f"unknown model {name!r}; choose from {sorted(MODEL_FACTORIES)}")
        model_seed = seed + sum(ord(char) for char in name)
        model = MODEL_FACTORIES[name](seed=model_seed)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = model.predict(x_test)
        predict_seconds = time.perf_counter() - start
        rows.append({
            "model": name,
            "task": task,
            "seed": seed,
            "train_size": train_size,
            "test_size": test_size,
            "accuracy": float(np.mean(predictions == y_test)),
            "fit_seconds": fit_seconds,
            "predict_ms_per_sample": 1000.0 * predict_seconds / test_size,
            "stored_numeric_values": model.stored_numeric_values(),
            "serialized_bytes": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)),
        })
    return {
        "metadata": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "task": task,
            "seed": seed,
            "train_size": train_size,
            "test_size": test_size,
            "input_shape": list(x_train.shape[1:]),
            "note": "Synthetic prototype benchmark; runtime is exploratory and not FLOP-normalized.",
        },
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the ECHO-AI architecture benchmark.")
    parser.add_argument("--task", choices=["token_presence", "endpoint_sum", "parity"], default="endpoint_sum")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="*", choices=sorted(MODEL_FACTORIES))
    parser.add_argument("--output", type=Path, default=Path("reports/latest"))
    args = parser.parse_args()
    report = run_benchmark(
        task=args.task, train_size=args.train_size, test_size=args.test_size,
        seed=args.seed, model_names=args.models,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = args.output / "benchmark_results.json", args.output / "benchmark_results.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["results"][0]))
        writer.writeheader()
        writer.writerows(report["results"])
    print(f"Wrote {json_path} and {csv_path}")
    print(f"{'MODEL':<10} {'ACCURACY':>10} {'FIT (s)':>10} {'PRED (ms)':>12} {'BYTES':>12}")
    for row in sorted(report["results"], key=lambda item: item["accuracy"], reverse=True):
        print(f"{row['model']:<10} {row['accuracy']:>10.3f} {row['fit_seconds']:>10.3f} "
              f"{row['predict_ms_per_sample']:>12.3f} {row['serialized_bytes']:>12}")


if __name__ == "__main__":
    main()
