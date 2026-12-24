import pytest
import torch
from echo.ablation import run_ablation
from echo.model import NeuralFieldLM

@pytest.mark.parametrize("kwargs", [
    {"use_relationships": False},
    {"use_concepts": False, "use_relationships": False},
])
def test_ablation_modes_forward_and_backprop(kwargs):
    model = NeuralFieldLM(embedding_dim=8, hidden_dim=12, num_concepts=4, top_k=2, **kwargs)
    tokens = torch.randint(0, 256, (2, 5))
    logits, state, activations = model(tokens)
    assert logits.shape == (2, 5, 256)
    assert state.shape == (2, 12)
    assert activations.shape == (2, 5, 4)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), torch.randint(0, 256, (10,)))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())

def test_relationships_require_concept_path():
    with pytest.raises(ValueError):
        NeuralFieldLM(use_concepts=False, use_relationships=True)

def test_ablation_runner_smoke_and_rejects_duplicate_seeds():
    train = "The quick brown fox jumps over the lazy dog. " * 20
    validation = "A small bird sings beside the river. " * 8
    result = run_ablation(train, validation, seeds=[7], steps=1, batch_size=2, sequence_length=8)
    assert set(result["summary"]) >= {"full_echo", "no_relationships", "no_concept_slots", "gru_baseline"}
    assert result["summary"]["seed_count"] == 1
    with pytest.raises(ValueError):
        run_ablation(train, validation, seeds=[7, 7], steps=1)
