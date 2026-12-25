import pytest
import torch

from echo.linguistic_probe import (
    CLASS_NAMES, byte_class, extract_representations, fit_linear_probe, run_linguistic_probe,
)
from echo.model import NeuralFieldLM


def tiny_model():
    return NeuralFieldLM(embedding_dim=8, hidden_dim=12, num_concepts=4, top_k=2)


def test_byte_classes_are_disjoint_and_cover_all_bytes():
    labels = [byte_class(value) for value in range(256)]
    assert set(labels) == set(range(len(CLASS_NAMES)))
    assert byte_class(ord(" ")) == 0
    assert byte_class(ord("!")) == 1
    assert byte_class(ord("7")) == 2
    assert byte_class(ord("Q")) == 3
    assert byte_class(ord("q")) == 4
    assert byte_class(0) == 5
    assert byte_class(200) == 6


def test_representation_extraction_shapes_and_next_byte_alignment():
    model = tiny_model()
    features = extract_representations(model, "Ab 7! " * 10, sequence_length=9)
    count = len(("Ab 7! " * 10).encode("utf-8")) - 1
    assert features["concept_slots"].shape == (count, 4)
    assert features["recurrent_state"].shape == (count, 12)
    assert features["byte_identity"].shape == (count, 256)
    assert features["labels"].shape == (count,)
    assert features["labels"][0].item() == byte_class(ord("b"))


def test_linear_probe_metrics_are_bounded():
    torch.manual_seed(1)
    x = torch.randn(120, 5)
    y = torch.arange(120) % len(CLASS_NAMES)
    result = fit_linear_probe(x[:90], y[:90], x[90:], y[90:], seed=2, epochs=2)
    for key in ("accuracy", "balanced_accuracy", "macro_f1"):
        assert 0.0 <= result[key] <= 1.0


def test_run_linguistic_probe_smoke_and_validation():
    with pytest.raises(ValueError):
        run_linguistic_probe("train " * 20, "validation " * 5, seeds=[1, 1], steps=1)
    result = run_linguistic_probe(
        "Some training text with digits 123 and punctuation! " * 20,
        "Held out text has words, digits 456, and marks? " * 10,
        seeds=[3], steps=1, batch_size=2, sequence_length=8,
        max_train_examples=100, max_validation_examples=80, probe_epochs=1,
    )
    metrics = result["runs"][0]["metrics"]
    assert "concept_slots" in metrics
    assert "recurrent_state" in metrics
    assert "concepts_plus_state" in metrics
    assert "current_byte_identity" in metrics
    assert "majority_class_baseline" in metrics
