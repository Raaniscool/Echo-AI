# ECHO-AI

**ECHO** is an experimental project exploring a continuously stateful, experience-driven neural architecture.

The first prototype is a byte-level recurrent neural field for English text. It combines a recurrent hidden state with a bounded set of learned concept slots and adaptive relationships. The model is intentionally small and inspectable so its behavior can be tested on CPU.

## Status

**Prototype:** Neural Field v0.1 implemented; local automated tests included. This is a research prototype, not evidence of human-like understanding or a proven replacement for transformer architectures.

## Quick start

```bash
python -m venv .venv
# Activate the environment, then:
pip install -e ".[test]"
pytest
```

Train on your own UTF-8 text file:

```bash
echo-train path/to/english.txt --steps 100 --checkpoint checkpoints/echo-v0.1.pt
```

Run the tiny built-in smoke experiment:

```bash
python scripts/train_tiny.py
```

## Project layout

- `src/echo/model.py` — recurrent neural field and inspectable concept activations.
- `src/echo/data.py` — UTF-8 byte encoding and next-byte batch sampling.
- `src/echo/train.py` — CPU-friendly training and checkpoint utilities.
- `tests/` — model, data, training, and checkpoint tests.
- `research/` — architecture and experiment notes.

## Important limitations

- Concept slots are learned latent vectors, not guaranteed human-interpretable concepts.
- The first version has a fixed maximum number of slots; activation is dynamic, but automatic node creation, merging, and pruning are not implemented.
- The first training objective is next-byte prediction. Curiosity, semantic understanding, and autonomous experimentation are future research questions, not current capabilities.
- Text-only training does not ground language in physical experience.
