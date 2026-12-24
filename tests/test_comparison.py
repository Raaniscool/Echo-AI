import pytest
import torch
from echo.baseline import ByteGRULM, count_parameters
from echo.experiment import evaluate_loss, run_comparison, split_documents, train_model
from echo.model import NeuralFieldLM

def test_gru_forward_and_streaming_state():
    model = ByteGRULM(embedding_dim=12, hidden_dim=16).eval()
    tokens = torch.randint(0, 256, (2, 7))
    whole, final_state, empty_field = model(tokens)
    first, state, _ = model(tokens[:, :3])
    second, streamed_state, _ = model(tokens[:, 3:], state)
    assert whole.shape == (2, 7, 256)
    assert empty_field.shape == (2, 7, 0)
    assert torch.allclose(whole, torch.cat((first, second), dim=1), atol=1e-6)
    assert torch.allclose(final_state, streamed_state, atol=1e-6)

def test_gru_rejects_bad_inputs():
    model = ByteGRULM()
    with pytest.raises(ValueError):
        model(torch.empty((1, 0), dtype=torch.long))
    with pytest.raises(TypeError):
        model(torch.ones((1, 2), dtype=torch.float32))
    with pytest.raises(ValueError):
        model(torch.tensor([[256]], dtype=torch.long))

def test_document_split_keeps_passages_separate():
    train, validation = split_documents("alpha passage\n\nbeta passage\n\ngamma passage", 0.34)
    assert train == "alpha passage\n\nbeta passage"
    assert validation == "gamma passage"
    train_crlf, validation_crlf = split_documents("first doc\r\n\r\nsecond doc")
    assert train_crlf == "first doc" and validation_crlf == "second doc"
    with pytest.raises(ValueError):
        split_documents("only one document")

def test_evaluation_is_deterministic_and_finite():
    model = NeuralFieldLM(embedding_dim=8, hidden_dim=12, num_concepts=4, top_k=2)
    value1 = evaluate_loss(model, "validation bytes!", sequence_length=5)
    value2 = evaluate_loss(model, "validation bytes!", sequence_length=5)
    assert value1 == value2
    assert torch.isfinite(torch.tensor(value1))

def test_both_architectures_train_with_shared_loop():
    corpus = "the small bird sings in the tree. " * 10
    models = (
        NeuralFieldLM(embedding_dim=8, hidden_dim=12, num_concepts=4, top_k=2),
        ByteGRULM(embedding_dim=8, hidden_dim=12),
    )
    for model in models:
        losses, seconds = train_model(model, corpus, steps=2, batch_size=2,
                                      sequence_length=8, learning_rate=1e-3, seed=7)
        assert len(losses) == 2
        assert all(torch.isfinite(torch.tensor(x)) for x in losses)
        assert seconds >= 0
        assert count_parameters(model) > 0

def test_default_parameter_counts_are_matched():
    echo_count = count_parameters(NeuralFieldLM())
    gru_count = count_parameters(ByteGRULM())
    assert abs(echo_count - gru_count) / max(echo_count, gru_count) < 0.01

def test_comparison_reports_heldout_loss_and_controls():
    train = "First document has enough words for training windows. " * 5
    validation = "Second document has enough words for validation windows. " * 5
    results = run_comparison(train, validation_text=validation, steps=2,
                             batch_size=2, sequence_length=8, seed=2)
    assert results["echo"]["parameters"] > 0
    assert results["gru"]["parameters"] > 0
    assert results["echo"]["validation_cross_entropy"] > 0
    assert results["gru"]["validation_cross_entropy"] > 0
    assert results["comparison"]["validation_bytes"] > 0
    assert results["comparison"]["parameter_difference_percent"] < 1.0

def test_multi_seed_comparison_reports_mean_and_stdev():
    train = "The quick brown fox jumps over the lazy dog. " * 20
    validation = "A small bird sings beside the river. " * 8
    results = run_comparison(train, validation_text=validation, seeds=[11, 22],
                             steps=2, batch_size=2, sequence_length=8)
    assert len(results["runs"]) == 2
    assert results["summary"]["seed_count"] == 2
    for model in ("echo", "gru"):
        metrics = results["summary"][model]["validation_cross_entropy"]
        assert len(metrics["values"]) == 2
        assert metrics["mean"] > 0
        assert metrics["stdev"] >= 0

def test_multi_seed_rejects_duplicates():
    with pytest.raises(ValueError):
        run_comparison("training text " * 30, validation_text="validation text",
                       seeds=[5, 5], steps=1, batch_size=1, sequence_length=4)
