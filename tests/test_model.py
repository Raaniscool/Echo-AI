import pytest
import torch

from echo.model import NeuralFieldLM


def small_model():
    return NeuralFieldLM(embedding_dim=12, hidden_dim=20, num_concepts=7, top_k=3)


def test_forward_shapes_and_activation_sparsity():
    model = small_model()
    tokens = torch.randint(0, 256, (2, 5), dtype=torch.long)
    logits, state, activations = model(tokens)
    assert logits.shape == (2, 5, 256)
    assert state.shape == (2, 20)
    assert activations.shape == (2, 5, 7)
    assert torch.allclose(activations.sum(-1), torch.ones(2, 5), atol=1e-6)
    assert torch.all((activations > 0).sum(-1) == 3)


def test_streaming_state_matches_single_pass_in_eval_mode():
    model = small_model().eval()
    tokens = torch.randint(0, 256, (2, 8), dtype=torch.long)
    whole, final_state, _ = model(tokens)
    first, state, _ = model(tokens[:, :3])
    second, streamed_state, _ = model(tokens[:, 3:], state)
    assert torch.allclose(whole, torch.cat((first, second), dim=1), atol=1e-6)
    assert torch.allclose(final_state, streamed_state, atol=1e-6)


def test_invalid_inputs_raise_clear_errors():
    model = small_model()
    with pytest.raises(ValueError):
        model(torch.ones(2, dtype=torch.long))
    with pytest.raises(TypeError):
        model(torch.ones((1, 2), dtype=torch.float32))
    with pytest.raises(ValueError):
        model(torch.tensor([[256]], dtype=torch.long))
    with pytest.raises(ValueError):
        NeuralFieldLM(num_concepts=2, top_k=3)


def test_gradients_reach_field_and_relationships():
    model = small_model()
    tokens = torch.randint(0, 256, (2, 6), dtype=torch.long)
    logits, _, _ = model(tokens)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), torch.randint(0, 256, (12,)))
    loss.backward()
    assert model.concept_keys.grad is not None
    assert model.concept_values.grad is not None
    assert model.relationship_logits.grad is not None
    assert torch.isfinite(model.relationship_logits.grad).all()


def test_adjacency_is_finite_and_has_zero_diagonal():
    adjacency = small_model().concept_adjacency()
    assert torch.isfinite(adjacency).all()
    assert torch.allclose(torch.diagonal(adjacency), torch.zeros(7))


def test_empty_batches_are_rejected():
    model = small_model()
    with pytest.raises(ValueError):
        model(torch.empty((0, 3), dtype=torch.long))
    with pytest.raises(ValueError):
        model.step(torch.empty((0,), dtype=torch.long), torch.empty((0, 20)))


def test_recurrent_state_changes_with_new_observations():
    model = small_model().eval()
    first = torch.tensor([[10, 11, 12]], dtype=torch.long)
    second = torch.tensor([[90, 91, 92]], dtype=torch.long)
    with torch.no_grad():
        state_a = model(first)[1]
        state_b = model(second)[1]
    assert not torch.allclose(state_a, state_b)


def test_forward_with_representations_matches_regular_forward():
    model = small_model().eval()
    tokens = torch.randint(0, 256, (2, 7), dtype=torch.long)
    with torch.no_grad():
        logits, state, activations = model(tokens)
        detailed_logits, detailed_state, detailed_activations, hidden = model.forward_with_representations(tokens)
    assert torch.allclose(logits, detailed_logits, atol=1e-6)
    assert torch.allclose(state, detailed_state, atol=1e-6)
    assert torch.allclose(activations, detailed_activations, atol=1e-6)
    assert hidden.shape == (2, 7, model.hidden_dim)
    assert torch.allclose(hidden[:, -1], state, atol=1e-6)
