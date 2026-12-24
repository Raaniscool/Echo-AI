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
    text = ("First document has enough words for training windows. " * 3
            + "\n\n" + "Second document has enough words for validation windows. " * 3)
    results = run_comparison(text, steps=2, batch_size=2, sequence_length=8, seed=2)
    assert results["echo"]["parameters"] > 0
    assert results["gru"]["parameters"] > 0
    assert results["echo"]["validation_cross_entropy"] > 0
    assert results["gru"]["validation_cross_entropy"] > 0
    assert results["comparison"]["validation_document_count"] == 1
    assert results["comparison"]["parameter_difference_percent"] < 1.0
