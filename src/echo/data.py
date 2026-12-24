"""Byte-level text encoding and contiguous next-byte batches."""

from __future__ import annotations

import torch
from torch import Tensor


VOCAB_SIZE = 256


def encode_text(text: str) -> Tensor:
    """Encode UTF-8 text as byte IDs in the range [0, 255]."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def decode_bytes(byte_ids: Tensor | list[int]) -> str:
    """Decode byte IDs, replacing incomplete/invalid UTF-8 sequences safely."""
    if isinstance(byte_ids, Tensor):
        values = byte_ids.detach().cpu().tolist()
    else:
        values = byte_ids
    if any(not isinstance(value, int) or value < 0 or value >= VOCAB_SIZE for value in values):
        raise ValueError("all byte IDs must be integers between 0 and 255")
    return bytes(values).decode("utf-8", errors="replace")


def sample_batch(data: Tensor, batch_size: int, sequence_length: int, *, generator=None) -> tuple[Tensor, Tensor]:
    """Sample aligned input/next-byte windows from a 1-D encoded corpus."""
    if data.ndim != 1 or data.dtype != torch.long:
        raise ValueError("data must be a 1-D torch.long tensor")
    if batch_size <= 0 or sequence_length <= 0:
        raise ValueError("batch_size and sequence_length must be positive")
    max_start = data.numel() - sequence_length - 1
    if max_start < 0:
        raise ValueError("corpus must contain at least sequence_length + 1 bytes")
    starts = torch.randint(max_start + 1, (batch_size,), generator=generator, device=data.device)
    offsets = torch.arange(sequence_length, device=data.device)
    positions = starts[:, None] + offsets[None, :]
    return data[positions], data[positions + 1]
