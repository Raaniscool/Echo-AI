"""Plain byte-level GRU language-model baseline for ECHO comparisons."""
from __future__ import annotations
from typing import Optional
import torch
from torch import Tensor, nn

class ByteGRULM(nn.Module):
    """Conventional embedding + GRU + linear byte predictor."""
    def __init__(self, vocab_size: int = 256, embedding_dim: int = 48, hidden_dim: int = 130) -> None:
        super().__init__()
        if vocab_size < 2 or embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("vocab_size must be >= 2 and dimensions must be positive")
        self.vocab_size, self.embedding_dim, self.hidden_dim = vocab_size, embedding_dim, hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.recurrent = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def initial_state(self, batch_size: int, device: Optional[torch.device] = None) -> Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return torch.zeros(1, batch_size, self.hidden_dim, device=device or self.embedding.weight.device)

    def forward(self, token_ids: Tensor, state: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
        if token_ids.ndim != 2 or token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must have non-empty shape [batch, time]")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long dtype")
        if token_ids.min() < 0 or token_ids.max() >= self.vocab_size:
            raise ValueError("token id is outside configured vocabulary")
        if state is not None:
            if state.shape != (1, token_ids.shape[0], self.hidden_dim):
                raise ValueError("initial state has an incompatible shape")
            if state.device != self.embedding.weight.device or state.dtype != self.embedding.weight.dtype:
                raise ValueError("state device and dtype must match the model")
        output, final_state = self.recurrent(self.embedding(token_ids), state)
        logits = self.output(output)
        # Empty final dimension documents that this baseline has no concept field.
        activations = logits.new_empty((token_ids.shape[0], token_ids.shape[1], 0))
        return logits, final_state, activations

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
