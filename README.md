# ECHO-AI

**ECHO** is an experimental project exploring a continuously stateful neural architecture. The first prototype is a byte-level recurrent neural field for English text, combining recurrent state with learned concept slots and adaptive relationships.

## Status

Neural Field v0.1 and a plain byte-level GRU comparison baseline are implemented. This is a research prototype, not evidence of human-like understanding or a proven replacement for other architectures.

## Quick start

```bash
python -m venv .venv
pip install -e ".[test]"
pytest
```

Train ECHO:

```bash
echo-train path/to/english.txt --steps 100 --checkpoint checkpoints/echo-v0.1.pt
```

Compare ECHO with the GRU baseline. Use multiple documents separated by blank lines; final documents are held out for validation:

```bash
echo-compare path/to/documents.txt --steps 200 --batch-size 8 --sequence-length 64 --output results/comparison.json
```

Tiny smoke experiment:

```bash
python scripts/train_tiny.py
```

## Project layout

- `src/echo/model.py` — recurrent neural field and concept activations.
- `src/echo/baseline.py` — conventional byte-level GRU baseline.
- `src/echo/data.py` — UTF-8 byte encoding and next-byte batch sampling.
- `src/echo/train.py` — ECHO training and checkpoint utilities.
- `src/echo/experiment.py` — shared training, document split, held-out evaluation, comparison CLI.
- `tests/` — model, data, training, baseline, and experiment tests.
- `research/` — architecture and experiment notes.

## Important limitations

- Concept slots are learned latent vectors, not guaranteed human-interpretable concepts.
- The first version has a fixed maximum number of slots; automatic node creation, merging, and pruning are not implemented.
- The objective is next-byte prediction. Curiosity, semantic understanding, and autonomous experimentation are future research questions, not current capabilities.
- Text-only training does not ground language in physical experience.
- One comparison run is not scientific evidence. Repeat across multiple seeds and licensed datasets before drawing conclusions.
