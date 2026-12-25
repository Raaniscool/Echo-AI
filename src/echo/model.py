"""A small, inspectable recurrent neural field language model."""
from __future__ import annotations
from typing import Optional
import torch
from torch import Tensor, nn
import torch.nn.functional as F

class NeuralFieldLM(nn.Module):
    """Byte-level recurrent model with optional concept and relation pathways."""
    def __init__(self, vocab_size: int = 256, embedding_dim: int = 48,
                 hidden_dim: int = 96, num_concepts: int = 24, top_k: int = 4,
                 use_concepts: bool = True, use_relationships: bool = True) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if min(embedding_dim, hidden_dim, num_concepts, top_k) <= 0:
            raise ValueError("model dimensions and top_k must be positive")
        if top_k > num_concepts:
            raise ValueError("top_k cannot exceed num_concepts")
        if use_relationships and not use_concepts:
            raise ValueError("relationships require concept processing")
        self.vocab_size, self.embedding_dim = vocab_size, embedding_dim
        self.hidden_dim, self.num_concepts, self.top_k = hidden_dim, num_concepts, top_k
        self.use_concepts, self.use_relationships = use_concepts, use_relationships
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.query = nn.Linear(hidden_dim, embedding_dim, bias=False)
        self.concept_keys = nn.Parameter(torch.randn(num_concepts, embedding_dim) * 0.04)
        self.concept_values = nn.Parameter(torch.randn(num_concepts, hidden_dim) * 0.04)
        self.relationship_logits = nn.Parameter(torch.zeros(num_concepts, num_concepts))
        if not use_concepts:
            self.concept_keys.requires_grad_(False)
            self.concept_values.requires_grad_(False)
            self.relationship_logits.requires_grad_(False)
            self.query.requires_grad_(False)
        elif not use_relationships:
            self.relationship_logits.requires_grad_(False)
        self.state_cell = nn.GRUCell(embedding_dim + hidden_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def initial_state(self, batch_size: int, device: Optional[torch.device] = None) -> Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return torch.zeros(batch_size, self.hidden_dim, device=device or self.concept_values.device)

    def concept_adjacency(self) -> Tensor:
        weights = torch.sigmoid(self.relationship_logits)
        weights = weights - torch.diag_embed(torch.diagonal(weights))
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def step(self, token_ids: Tensor, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if token_ids.ndim != 1 or token_ids.shape[0] == 0:
            raise ValueError("token_ids must have non-empty shape [batch]")
        if state.shape != (token_ids.shape[0], self.hidden_dim):
            raise ValueError("state shape does not match batch size and hidden_dim")
        if state.device != self.concept_values.device or state.dtype != self.concept_values.dtype:
            raise ValueError("state device and dtype must match the model")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long dtype")
        if token_ids.min() < 0 or token_ids.max() >= self.vocab_size:
            raise ValueError("token id is outside configured vocabulary")
        embedded = self.embedding(token_ids)
        if self.use_concepts:
            query = F.normalize(self.query(state), dim=-1)
            keys = F.normalize(self.concept_keys, dim=-1)
            scores = query @ keys.transpose(0, 1)
            selected = scores.topk(self.top_k, dim=-1).indices
            mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
            activations = F.softmax(scores.masked_fill(~mask, torch.finfo(scores.dtype).min), dim=-1)
            if self.use_relationships:
                adjacency = self.concept_adjacency()
                values = torch.tanh(self.concept_values + adjacency @ self.concept_values)
            else:
                values = torch.tanh(self.concept_values)
            field_context = activations @ values
        else:
            activations = embedded.new_zeros((token_ids.shape[0], self.num_concepts))
            field_context = state.new_zeros((token_ids.shape[0], self.hidden_dim))
        next_state = self.state_cell(torch.cat((embedded, field_context), dim=-1), state)
        logits = self.output(self.output_norm(next_state))
        return logits, next_state, activations

    def forward(self, token_ids: Tensor, state: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
        if token_ids.ndim != 2 or token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must have non-empty shape [batch, time]")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long dtype")
        if state is None:
            state = self.initial_state(token_ids.shape[0], token_ids.device)
        if state.shape != (token_ids.shape[0], self.hidden_dim):
            raise ValueError("initial state has an incompatible shape")
        logits_steps, activation_steps = [], []
        current = state
        for index in range(token_ids.shape[1]):
            logits, current, activations = self.step(token_ids[:, index], current)
            logits_steps.append(logits)
            activation_steps.append(activations)
        return torch.stack(logits_steps, 1), current, torch.stack(activation_steps, 1)

    def forward_with_representations(
        self, token_ids: Tensor, state: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return logits, final state, concept activations, and per-byte recurrent states."""
        if token_ids.ndim != 2 or token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must have non-empty shape [batch, time]")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long dtype")
        if state is None:
            state = self.initial_state(token_ids.shape[0], token_ids.device)
        if state.shape != (token_ids.shape[0], self.hidden_dim):
            raise ValueError("initial state has an incompatible shape")
        logits_steps, activation_steps, state_steps = [], [], []
        current = state
        for index in range(token_ids.shape[1]):
            logits, current, activations = self.step(token_ids[:, index], current)
            logits_steps.append(logits)
            activation_steps.append(activations)
            state_steps.append(current)
        return (
            torch.stack(logits_steps, 1),
            current,
            torch.stack(activation_steps, 1),
            torch.stack(state_steps, 1),
        )
