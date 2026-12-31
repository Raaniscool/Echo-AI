from pathlib import Path

import torch

from echo.workbench import (
    MODEL_LABELS,
    build_model,
    generate_text,
    load_workbench_checkpoint,
    save_workbench_checkpoint,
    split_training_text,
    train_workbench_model,
)


def test_all_model_variants_construct():
    assert set(MODEL_LABELS) == {
        "echo", "echo_no_relationships", "echo_no_concepts", "gru"
    }
    for kind in MODEL_LABELS:
        assert build_model(kind) is not None


def test_split_training_text_creates_train_and_validation():
    train, validation = split_training_text(("hello world\n" * 20))
    assert len(train) > len(validation) > 2


def test_train_save_load_and_generate(tmp_path: Path):
    torch.manual_seed(10)
    text = ("Alice was beginning to get very tired of sitting by her sister. " * 20)
    train_text, validation_text = split_training_text(text)
    model = build_model("echo")
    metrics, optimizer = train_workbench_model(
        model, train_text, validation_text,
        steps=2, batch_size=2, sequence_length=8, seed=9,
    )
    assert metrics["steps"] == 2
    assert metrics["validation_cross_entropy"] > 0
    checkpoint = save_workbench_checkpoint(
        model, tmp_path / "echo.pt", kind="echo", step=2,
        metrics=metrics, optimizer=optimizer,
    )
    loaded, payload = load_workbench_checkpoint(checkpoint)
    assert payload["step"] == 2
    assert generate_text(loaded, "Alice", max_new_bytes=8, top_k=4)
