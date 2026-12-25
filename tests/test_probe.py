import pytest
import torch
from echo.model import NeuralFieldLM
from echo.probe import collect_activations, summarize_activations, run_probe

def tiny_model():
    return NeuralFieldLM(embedding_dim=8, hidden_dim=12, num_concepts=4, top_k=2)

def test_collect_activations_returns_valid_distribution():
    model = tiny_model()
    activations = collect_activations(model, "A short validation passage. " * 5, sequence_length=7)
    assert activations.ndim == 2 and activations.shape[1] == 4
    assert torch.allclose(activations.sum(-1), torch.ones(activations.shape[0]), atol=1e-6)
    assert torch.all((activations > 0).sum(-1) == 2)

def test_summary_reports_bounded_metrics():
    model = tiny_model()
    activations = collect_activations(model, "Testing concept slots. " * 5)
    result = summarize_activations(model, activations, segments=3)
    assert 0 <= result["normalized_usage_entropy"] <= 1
    assert 1 <= result["effective_slots"] <= 4
    assert result["tokens_analyzed"] == activations.shape[0]
    assert len(result["selection_frequency"]) == 4
    assert result["mean_pairwise_segment_js_divergence_nats"] >= -1e-10

def test_probe_rejects_bad_inputs_and_runs_smoke():
    with pytest.raises(ValueError):
        summarize_activations(tiny_model(), torch.ones(1, 3), segments=2)
    with pytest.raises(ValueError):
        run_probe("train " * 20, "validation " * 5, seeds=[1, 1], steps=1)
    result = run_probe("train text " * 20, "validation text " * 8,
                       seeds=[3], steps=1, batch_size=2, sequence_length=8, segments=2)
    assert len(result["runs"]) == 1
    assert result["runs"][0]["probe"]["concept_slots"] == 24
