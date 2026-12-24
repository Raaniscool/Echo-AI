"""Run a tiny smoke experiment without downloading a dataset."""

from echo.model import NeuralFieldLM
from echo.train import train_steps


if __name__ == "__main__":
    text = (
        "the bird can fly. the fish can swim. the dog can run. "
        "water is wet. ice is cold. the sun is bright. "
    ) * 30
    model = NeuralFieldLM(embedding_dim=24, hidden_dim=48, num_concepts=12, top_k=3)
    losses = train_steps(model, text, steps=40, batch_size=4, sequence_length=32)
    print(f"smoke test loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
