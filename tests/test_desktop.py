from echo.workbench import MODEL_LABELS, build_model, generate_text, split_training_text


def test_available_model_variants():
    assert set(MODEL_LABELS) == {
        "echo", "echo_no_relationships", "echo_no_concepts", "gru"
    }
    for kind in MODEL_LABELS:
        assert build_model(kind) is not None


def test_split_training_text_produces_train_and_validation():
    train, validation = split_training_text("A small example training corpus. " * 30)
    assert len(train) > 0
    assert len(validation) > 0


def test_generation_runs_for_small_untrained_model():
    model = build_model("echo")
    output = generate_text(model, "Hello", max_new_bytes=4, top_k=4)
    assert isinstance(output, str)
