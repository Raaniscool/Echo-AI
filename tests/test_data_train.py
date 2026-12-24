import pytest
import torch

from echo.data import decode_bytes, encode_text, sample_batch
from echo.model import NeuralFieldLM
from echo.train import load_checkpoint, save_checkpoint, train_steps


def test_utf8_round_trip_including_non_ascii():
    original = "Hello, ECHO! café 🌍"
    assert decode_bytes(encode_text(original)) == original


def test_decode_rejects_out_of_range_ids():
    with pytest.raises(ValueError):
        decode_bytes([256])


def test_sample_batch_alignment_and_shapes():
    data = torch.arange(20, dtype=torch.long)
    x, y = sample_batch(data, batch_size=4, sequence_length=5, generator=torch.Generator().manual_seed(1))
    assert x.shape == y.shape == (4, 5)
    assert torch.equal(y, x + 1)


def test_sample_batch_rejects_short_or_invalid_data():
    with pytest.raises(ValueError):
        sample_batch(torch.arange(3), 2, 3)
    with pytest.raises(ValueError):
        sample_batch(torch.arange(8, dtype=torch.float32), 2, 2)


def test_training_runs_and_loss_is_finite():
    torch.manual_seed(4)
    model = NeuralFieldLM(embedding_dim=12, hidden_dim=20, num_concepts=8, top_k=3)
    corpus = ("the bird can fly and the fish can swim. ") * 20
    losses = train_steps(model, corpus, steps=5, batch_size=2, sequence_length=12, seed=3)
    assert len(losses) == 5
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)


def test_checkpoint_round_trip(tmp_path):
    model = NeuralFieldLM(embedding_dim=12, hidden_dim=20, num_concepts=8, top_k=3)
    path = tmp_path / "nested" / "model.pt"
    save_checkpoint(model, path, step=17)
    restored, step = load_checkpoint(path)
    assert step == 17
    assert restored.embedding_dim == model.embedding_dim
    sample = torch.randint(0, 256, (1, 4))
    with torch.no_grad():
        original_logits = model(sample)[0]
        restored_logits = restored(sample)[0]
    assert torch.allclose(original_logits, restored_logits)


def test_training_rejects_bad_arguments():
    model = NeuralFieldLM(embedding_dim=8, hidden_dim=12, num_concepts=4, top_k=2)
    with pytest.raises(ValueError):
        train_steps(model, "some text", steps=0)
    with pytest.raises(ValueError):
        train_steps(model, "short", sequence_length=100)
