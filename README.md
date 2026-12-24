# ECHO-AI

**ECHO** is an experimental project exploring a continuously stateful neural architecture. The first prototype is a byte-level recurrent neural field for English text, combining recurrent state with learned concept slots and adaptive relationships.

## Status

Neural Field v0.1 and a parameter-matched plain byte-level GRU comparison baseline are implemented. The first five-seed experiment on a public-domain English book is complete. ECHO achieved lower held-out byte loss in that limited experiment, but trained about 3.9 times slower. This is an early result on one book, not proof of general superiority or human-like understanding.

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

Compare ECHO with the GRU baseline using a single text file containing blank-line-separated documents:

```bash
echo-compare path/to/documents.txt --steps 200 --batch-size 8 --sequence-length 64 --output results/comparison.json
```

For a fairer multi-seed run with an explicit validation file:

```bash
echo-compare train.txt --validation-file validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/five-seed.json
```

Prepare the public-domain Alice corpus locally:

```bash
python scripts/prepare_gutenberg.py --output-dir data/alice --validation-chapters 2
```

The preparation script downloads Project Gutenberg ebook #11 and holds out the final two chapters. See `research/ALICE_BENCHMARK.md` for the first result and its limitations.

A GitHub Actions workflow runs tests and the five-seed benchmark on pushes to `foundation/neural-field-v0.1`. Its JSON report is uploaded as a workflow artifact.

Tiny smoke experiment:

```bash
python scripts/train_tiny.py
```

## Project layout

- `src/echo/model.py` — recurrent neural field and concept activations.
- `src/echo/baseline.py` — conventional byte-level GRU baseline.
- `src/echo/data.py` — UTF-8 byte encoding and next-byte batch sampling.
- `src/echo/train.py` — ECHO training and checkpoint utilities.
- `src/echo/experiment.py` — shared training, document split, held-out evaluation, multi-seed comparison CLI.
- `scripts/prepare_gutenberg.py` — downloads and splits the public-domain benchmark by chapter.
- `tests/` — model, data, training, baseline, and experiment tests.
- `research/` — architecture, experiment plans, and recorded results.

## Important limitations

- Concept slots are learned latent vectors, not guaranteed human-interpretable concepts.
- The first version has a fixed maximum number of slots; automatic node creation, merging, and pruning are not implemented.
- The objective is next-byte prediction. Curiosity, semantic understanding, and autonomous experimentation are future research questions, not current capabilities.
- Text-only training does not ground language in physical experience.
- One book and five seeds are only an initial benchmark. Results must be replicated on different authors, genres, and independently sourced corpora.
