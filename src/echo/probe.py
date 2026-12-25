"""Measure how ECHO's learned concept slots are used on held-out text."""
from __future__ import annotations
import argparse, json, math, random, statistics
from pathlib import Path
import torch
from .data import encode_text
from .experiment import train_model
from .model import NeuralFieldLM

def _entropy(probabilities: list[float]) -> float:
    return -sum(p * math.log(p) for p in probabilities if p > 0.0)

def _js_divergence(left: list[float], right: list[float]) -> float:
    middle = [(a + b) / 2.0 for a, b in zip(left, right)]
    return _entropy(middle) - (_entropy(left) + _entropy(right)) / 2.0

def collect_activations(model: NeuralFieldLM, text: str, *, sequence_length: int = 64) -> torch.Tensor:
    """Collect sparse concept weights while carrying recurrent state across chunks."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    data = encode_text(text).to(next(model.parameters()).device)
    if data.numel() < 2:
        raise ValueError("validation text must contain at least two bytes")
    model.eval()
    state, chunks = None, []
    with torch.no_grad():
        for start in range(0, data.numel() - 1, sequence_length):
            x = data[start:min(start + sequence_length, data.numel() - 1)].unsqueeze(0)
            _, state, activations = model(x, state)
            chunks.append(activations.squeeze(0).cpu())
    return torch.cat(chunks, dim=0)

def summarize_activations(model: NeuralFieldLM, activations: torch.Tensor, *, segments: int = 4) -> dict:
    """Summarize slot selection, activation strength, temporal allocation, and vector similarity."""
    if activations.ndim != 2 or activations.shape[1] != model.num_concepts or activations.shape[0] == 0:
        raise ValueError("activations must have shape [non-empty time, num_concepts]")
    if segments < 2 or segments > activations.shape[0]:
        raise ValueError("segments must be between 2 and the number of activation steps")
    if not torch.isfinite(activations).all() or (activations < 0).any():
        raise ValueError("activations must be finite and non-negative")
    if not torch.allclose(activations.sum(-1), torch.ones(activations.shape[0]), atol=1e-5):
        raise ValueError("each activation row must sum to one")
    selected = activations > 0
    selection_counts = selected.sum(0).tolist()
    selection_frequency = [count / activations.shape[0] for count in selection_counts]
    mean_mass = activations.mean(0).tolist()
    total_mass = sum(mean_mass)
    usage = [value / total_mass for value in mean_mass] if total_mass else [0.0] * model.num_concepts
    usage_entropy = _entropy(usage)
    effective_slots = math.exp(usage_entropy)
    safe = activations.clamp_min(1e-12)
    token_entropy_mean = float((-(safe * safe.log()).sum(-1)).mean())
    boundaries = [round(i * activations.shape[0] / segments) for i in range(segments + 1)]
    segment_usage = []
    for index in range(segments):
        part = activations[boundaries[index]:boundaries[index + 1]]
        mass = part.mean(0).tolist()
        denominator = sum(mass)
        segment_usage.append([value / denominator for value in mass] if denominator else [0.0] * model.num_concepts)
    divergences = [_js_divergence(segment_usage[i], segment_usage[j])
                   for i in range(segments) for j in range(i + 1, segments)]
    vectors = torch.nn.functional.normalize(model.concept_values.detach().cpu(), dim=-1)
    cosine = vectors @ vectors.T
    off_diagonal = cosine[~torch.eye(model.num_concepts, dtype=torch.bool)]
    return {
        "tokens_analyzed": int(activations.shape[0]), "concept_slots": model.num_concepts, "top_k": model.top_k,
        "selection_frequency": selection_frequency, "mean_activation_mass": mean_mass,
        "normalized_usage_entropy": (usage_entropy / math.log(model.num_concepts)) if model.num_concepts > 1 else 0.0,
        "effective_slots": effective_slots, "mean_per_token_activation_entropy": token_entropy_mean,
        "mean_pairwise_segment_js_divergence_nats": statistics.mean(divergences) if divergences else 0.0,
        "segment_usage": segment_usage,
        "mean_absolute_off_diagonal_value_cosine": float(off_diagonal.abs().mean()),
    }

def run_probe(train_text: str, validation_text: str, *, seeds: list[int], steps: int = 250,
              batch_size: int = 8, sequence_length: int = 64, segments: int = 4) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if segments < 2 or len(encode_text(validation_text)) - 1 < segments:
        raise ValueError("validation text must contain at least segments + 1 UTF-8 bytes, and segments must be at least 2")
    if not train_text.strip() or not validation_text.strip():
        raise ValueError("training and validation text must be non-empty")
    runs = []
    for seed in seeds:
        torch.manual_seed(seed); random.seed(seed)
        model = NeuralFieldLM()
        _, training_seconds = train_model(model, train_text, steps=steps, batch_size=batch_size,
            sequence_length=sequence_length, learning_rate=3e-3, seed=seed)
        activations = collect_activations(model, validation_text, sequence_length=sequence_length)
        runs.append({"seed": seed, "training_seconds": training_seconds,
                     "probe": summarize_activations(model, activations, segments=segments)})
    return {"runs": runs, "controls": {"seeds": seeds, "steps": steps, "batch_size": batch_size,
        "sequence_length": sequence_length, "learning_rate": 0.003, "optimizer": "AdamW",
        "segments": segments, "evaluation": "sequential held-out bytes with recurrent state carried across chunks"},
        "interpretation_notes": [
            "A slot being active does not establish that it represents a human-readable concept.",
            "Segment divergence measures changes in slot allocation, not semantic stability.",
            "Value-vector cosine similarity is a geometric diagnostic, not proof of concept quality."]}

def main() -> None:
    parser = argparse.ArgumentParser(description="Probe ECHO concept-slot usage on held-out text.")
    parser.add_argument("--alice-train", type=Path, required=True)
    parser.add_argument("--alice-validation", type=Path, required=True)
    parser.add_argument("--oz-train", type=Path, required=True)
    parser.add_argument("--oz-validation", type=Path, required=True)
    parser.add_argument("--seeds", default="101,202,303,404,505")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/concept-probe-results.json"))
    args = parser.parse_args()
    paths = (args.alice_train, args.alice_validation, args.oz_train, args.oz_validation)
    if any(not path.is_file() for path in paths): parser.error("all four corpus paths must exist")
    try: seeds = [int(value.strip()) for value in args.seeds.split(",")]
    except ValueError: parser.error("--seeds must be comma-separated integers")
    results = {}
    for corpus, train_path, validation_path in (
        ("alice", args.alice_train, args.alice_validation), ("wizard_of_oz", args.oz_train, args.oz_validation)):
        results[corpus] = run_probe(train_path.read_text(encoding="utf-8"),
            validation_path.read_text(encoding="utf-8"), seeds=seeds, steps=args.steps,
            batch_size=args.batch_size, sequence_length=args.sequence_length, segments=args.segments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2)); print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
