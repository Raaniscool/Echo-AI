"""Small deterministic sequence tasks for validating benchmark infrastructure."""

from __future__ import annotations

from typing import Literal

import numpy as np

TaskName = Literal["token_presence", "endpoint_sum", "parity"]


def make_dataset(
    n_samples: int,
    *,
    seed: int,
    task: TaskName = "endpoint_sum",
    sequence_length: int = 6,
    vocabulary_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one-hot token sequences and deterministic class labels.

    endpoint_sum: (first_token + last_token) mod 4.
    parity: parity of the number of odd-valued tokens.

    This synthetic task validates the pipeline; it is not natural-language data.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    if vocabulary_size < 4:
        raise ValueError("vocabulary_size must be at least 4")
    if task not in ("token_presence", "endpoint_sum", "parity"):
        raise ValueError(f"unsupported task: {task}")

    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocabulary_size, size=(n_samples, sequence_length))
    features = np.eye(vocabulary_size, dtype=np.float32)[tokens]
    if task == "token_presence":
        labels = np.any(tokens == 0, axis=1).astype(np.int64)
    elif task == "endpoint_sum":
        labels = (tokens[:, 0] + tokens[:, -1]) % 4
    else:
        labels = np.sum(tokens % 2, axis=1) % 2
    return features, labels.astype(np.int64)


def make_train_test(
    train_size: int,
    test_size: int,
    *,
    seed: int,
    task: TaskName = "endpoint_sum",
    sequence_length: int = 6,
    vocabulary_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create independent train and test samples from separate RNG seeds."""
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be positive")
    x_train, y_train = make_dataset(
        train_size, seed=seed, task=task,
        sequence_length=sequence_length, vocabulary_size=vocabulary_size,
    )
    x_test, y_test = make_dataset(
        test_size, seed=seed + 1_000_003, task=task,
        sequence_length=sequence_length, vocabulary_size=vocabulary_size,
    )
    return x_train, y_train, x_test, y_test
