"""Shared training, checkpoint, and text-generation helpers for the local workbench."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .baseline import ByteGRULM
from .data import decode_bytes, encode_text, sample_batch
from .model import NeuralFieldLM

MODEL_LABELS = {
    "echo": "ECHO · full neural field",
    "echo_no_relationships": "ECHO · without relationships",
    "echo_no_concepts": "ECHO · without concept slots",
    "gru": "GRU · conventional baseline",
}


def build_model(kind: str) -> nn.Module:
    """Create one of the four architectures used in the project."""
    if kind == "echo":
        return NeuralFieldLM()
    if kind == "echo_no_relationships":
        return NeuralFieldLM(use_relationships=False)
    if kind == "echo_no_concepts":
        return NeuralFieldLM(use_concepts=False, use_relationships=False)
    if kind == "gru":
        return ByteGRULM()
    raise ValueError(f"Unknown model type: {kind}")


def model_config(model: nn.Module) -> dict:
    if isinstance(model, NeuralFieldLM):
        return {
            "vocab_size": model.vocab_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "num_concepts": model.num_concepts,
            "top_k": model.top_k,
            "use_concepts": model.use_concepts,
            "use_relationships": model.use_relationships,
        }
    if isinstance(model, ByteGRULM):
        return {
            "vocab_size": model.vocab_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
        }
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def save_workbench_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    kind: str,
    step: int,
    metrics: dict | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    source_label: str = "",
) -> Path:
    """Atomically persist weights, configuration, training metadata, and optimizer."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "model_kind": kind,
        "config": model_config(model),
        "model_state": model.state_dict(),
        "step": int(step),
        "metrics": metrics or {},
        "source_label": source_label,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    return destination


def load_workbench_checkpoint(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict]:
    """Load a workbench checkpoint, including legacy ECHO v1 checkpoints."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint is not a valid dictionary")
    version = payload.get("format_version")
    if version == 1:
        kind = "echo"
        config = dict(payload.get("config") or {})
        config.setdefault("use_concepts", True)
        config.setdefault("use_relationships", True)
    elif version == 2:
        kind = payload.get("model_kind")
        config = payload.get("config")
    else:
        raise ValueError("Unsupported checkpoint format")
    state = payload.get("model_state")
    if kind not in MODEL_LABELS or not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("Checkpoint is missing model type, configuration, or weights")
    if kind == "echo":
        model = NeuralFieldLM(**config)
    elif kind == "echo_no_relationships":
        config = {**config, "use_concepts": True, "use_relationships": False}
        model = NeuralFieldLM(**config)
    elif kind == "echo_no_concepts":
        config = {**config, "use_concepts": False, "use_relationships": False}
        model = NeuralFieldLM(**config)
    else:
        model = ByteGRULM(**config)
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model, payload


def split_training_text(text: str, validation_text: str | None = None) -> tuple[str, str]:
    """Use an explicit validation file, or hold out the final 10% of the text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if validation_text is not None:
        train_part = text
        validation_part = validation_text.strip()
    else:
        if len(text) < 30:
            raise ValueError("Please provide a larger text corpus for training.")
        cut = max(1, min(len(text) - 1, int(len(text) * 0.9)))
        train_part, validation_part = text[:cut], text[cut:]
    if len(encode_text(train_part)) < 2 or len(encode_text(validation_part)) < 2:
        raise ValueError("Training and validation text must each contain at least two bytes.")
    return train_part, validation_part


def evaluate_model(model: nn.Module, text: str, *, sequence_length: int = 64) -> float:
    data = encode_text(text).to(next(model.parameters()).device)
    if data.numel() < 2:
        raise ValueError("Validation text must contain at least two bytes.")
    model.eval()
    state = None
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, data.numel() - 1, sequence_length):
            x = data[start : min(start + sequence_length, data.numel() - 1)].unsqueeze(0)
            y = data[start + 1 : start + 1 + x.shape[1]].unsqueeze(0)
            logits, state, _ = model(x, state)
            total_loss += float(
                F.cross_entropy(
                    logits.reshape(-1, model.vocab_size),
                    y.reshape(-1),
                    reduction="sum",
                )
            )
            total_tokens += y.numel()
    return total_loss / max(1, total_tokens)


def train_workbench_model(
    model: nn.Module,
    train_text: str,
    validation_text: str,
    *,
    steps: int = 250,
    batch_size: int = 4,
    sequence_length: int = 64,
    learning_rate: float = 3e-3,
    seed: int = 1234,
    optimizer_state: dict | None = None,
    on_step: Callable[[int, int, float, list[float]], None] | None = None,
) -> tuple[dict, torch.optim.Optimizer]:
    """Train in small batches and report validation loss at the end."""
    if min(steps, batch_size, sequence_length) <= 0 or learning_rate <= 0:
        raise ValueError("Training settings must all be positive.")
    device = next(model.parameters()).device
    data = encode_text(train_text).to(device)
    if data.numel() < sequence_length + 1:
        raise ValueError(
            f"Training corpus has {data.numel()} bytes; sequence length {sequence_length} "
            "requires at least sequence_length + 1 bytes."
        )
    generator = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    if optimizer_state:
        try:
            optimizer.load_state_dict(optimizer_state)
        except (ValueError, KeyError):
            pass
    # Respect the learning rate currently selected in the dashboard, even on resume.
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    losses: list[float] = []
    model.train()
    started = time.perf_counter()
    notify_every = max(1, steps // 100)
    for step in range(1, steps + 1):
        inputs, targets = sample_batch(
            data, batch_size, sequence_length, generator=generator
        )
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, model.vocab_size), targets.reshape(-1)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss detected; training stopped.")
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        if any(not torch.isfinite(gradient).all() for gradient in gradients):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite gradient detected; training stopped.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scalar_loss = float(loss.detach().cpu())
        losses.append(scalar_loss)
        if on_step and (step % notify_every == 0 or step == steps):
            on_step(step, steps, scalar_loss, losses)
    elapsed = time.perf_counter() - started
    validation_loss = evaluate_model(
        model, validation_text, sequence_length=sequence_length
    )
    metrics = {
        "steps": steps,
        "initial_train_loss": losses[0],
        "final_train_loss": losses[-1],
        "validation_cross_entropy": validation_loss,
        "training_seconds": elapsed,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "learning_rate": learning_rate,
        "seed": seed,
    }
    return metrics, optimizer


def generate_text(
    model: nn.Module,
    prompt: str,
    *,
    max_new_bytes: int = 180,
    temperature: float = 0.8,
    top_k: int = 24,
    seed: int | None = None,
) -> str:
    """Generate a byte continuation from a prompt using the model's recurrent state."""
    if max_new_bytes <= 0 or temperature <= 0 or top_k <= 0:
        raise ValueError("Generation settings must be positive.")
    device = next(model.parameters()).device
    prompt = prompt if prompt else " "
    input_ids = encode_text(prompt).unsqueeze(0).to(device)
    model.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    generated: list[int] = []
    with torch.no_grad():
        logits, state, _ = model(input_ids)
        for _ in range(max_new_bytes):
            scores = logits[0, -1] / temperature
            k = min(top_k, scores.numel())
            threshold = torch.topk(scores, k).values[-1]
            scores = scores.masked_fill(scores < threshold, float("-inf"))
            probabilities = torch.softmax(scores, dim=-1)
            next_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
            generated.append(next_id)
            next_input = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, state, _ = model(next_input, state)
    return decode_bytes(generated)
