"""A small, inspectable recurrent neural field language model.

This is a research prototype, not a claim of human-like understanding.
The bounded concept slots are learned latent vectors; their activations and
learned relationships change during training and inference.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class NeuralFieldLM(nn.Module):
    """Byte-level recurrent model with an adaptive, bounded concept field."""

    def __init__(
        self,
        vocab_size: int = 256,
        embedding_dim: int = 48,
        hidden_dim: int = 96,
        num_concepts: int = 24,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if min(embedding_dim, hidden_dim, num_concepts, top_k) <= 0:
            raise ValueError("model dimensions and top_k must be positive")
        if top_k > num_concepts:
            raise ValueError("top_k cannot exceed num_concepts")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_concepts = num_concepts
        self.top_k = top_k

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.query = nn.Linear(hidden_dim, embedding_dim, bias=False)
        self.concept_keys = nn.Parameter(torch.randn(num_concepts, embedding_dim) * 0.04)
        self.concept_values = nn.Parameter(torch.randn(num_concepts, hidden_dim) * 0.04)
        self.relationship_logits = nn.Parameter(torch.zeros(num_concepts, num_concepts))
        self.state_cell = nn.GRUCell(embedding_dim + hidden_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def initial_state(self, batch_size: int, device: Optional[torch.device] = None) -> Tensor:
        """Create a zero recurrent state for a new batch/stream."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return torch.zeros(batch_size, self.hidden_dim, device=device or self.concept_values.device)

    def concept_adjacency(self) -> Tensor:
        """Return learned, row-normalized relationship strengths."""
        weights = torch.sigmoid(self.relationship_logits)
        weights = weights - torch.diag_embed(torch.diagonal(weights))
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def step(self, token_ids: Tensor, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Process one time step; returns logits, next state, concept activations."""
        if token_ids.ndim != 1:
            raise ValueError("token_ids must have shape [batch]")
        if token_ids.shape[0] == 0:
            raise ValueError("batch dimension must not be empty")
        if state.shape != (token_ids.shape[0], self.hidden_dim):
            raise ValueError("state shape does not match batch size and hidden_dim")
        parameter = self.concept_values
        if state.device != parameter.device or state.dtype != parameter.dtype:
            raise ValueError("state device and dtype must match the model")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long dtype")
        if token_ids.numel() and (token_ids.min() < 0 or token_ids.max() >= self.vocab_size):
            raise ValueError("token id is outside configured vocabulary")

        embedded = self.embedding(token_ids)
        query = F.normalize(self.query(state), dim=-1)
        keys = F.normalize(self.concept_keys, dim=-1)
        scores = query @ keys.transpose(0, 1)

        selected = scores.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
        sparse_scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        activations = F.softmax(sparse_scores, dim=-1)

        adjacency = self.concept_adjacency()
        related_values = torch.tanh(self.concept_values + adjacency @ self.concept_values)
        field_context = activations @ related_values
        next_state = self.state_cell(torch.cat((embedded, field_context), dim=-1), state)
        logits = self.output(self.output_norm(next_state))
        return logits, next_state, activations

    def forward(
        self, token_ids: Tensor, state: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Process [batch, time] byte IDs and return logits, final state, activations.

        Activations have shape [batch, time, num_concepts]. The returned state
        can be passed into the next call to continue a stream.
        """
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, time]")
        if token_ids.shape[0] == 0:
            raise ValueError("batch dimension must not be empty")
        if token_ids.shape[1] == 0:
            raise ValueError("time dimension must not be empty")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long dtype")
        if state is None:
            state = self.initial_state(token_ids.shape[0], token_ids.device)
        if state.shape != (token_ids.shape[0], self.hidden_dim):
            raise ValueError("initial state has an incompatible shape")

        logits_by_step = []
        activations_by_step = []
        current = state
        for time_index in range(token_ids.shape[1]):
            logits, current, activations = self.step(token_ids[:, time_index], current)
            logits_by_step.append(logits)
            activations_by_step.append(activations)
        return (
            torch.stack(logits_by_step, dim=1),
            current,
            torch.stack(activations_by_step, dim=1),
        )
