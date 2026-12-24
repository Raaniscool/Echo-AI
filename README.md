# ECHO-AI

**ECHO** is an experimental project exploring a continuously stateful neural architecture. The first prototype is a byte-level recurrent neural field for English text, combining recurrent state with learned concept slots and adaptive relationships.

## Status

Neural Field v0.1 and a parameter-matched plain byte-level GRU comparison baseline are implemented. Two five-seed, paired comparisons have completed on public-domain fiction by different authors and in different genres. ECHO achieved about 9.27% lower mean held-out byte loss on Alice and 9.47% lower on The Wonderful Wizard of Oz; all five seeds favored ECHO on both books. ECHO trained about 3.9 times slower in these runs. This is encouraging preliminary evidence, not proof of general superiority or human-like understanding. See the detailed reports in `research/`.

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

Prepare the two public-domain corpora locally:

```bash
python scripts/prepare_gutenberg.py --output-dir data/alice --validation-chapters 2
python scripts/prepare_oz.py --output-dir data/oz --validation-chapters 5
```

- Alice: Project Gutenberg ebook #11, Lewis Carroll; first ten chapters train, final two chapters validate.
- Wizard of Oz: Project Gutenberg ebook #55, L. Frank Baum; first nineteen chapters train, final five chapters validate.

Both scripts download the texts at runtime. See `research/ALICE_BENCHMARK.md`, `research/OZ_BENCHMARK.md`, and `research/EXPERIMENT_PLAN.md`.

GitHub Actions runs tests, the five-seed comparisons, and four-way component ablations on both corpora when this research branch is updated. Ablations compare full ECHO, ECHO without relationship message passing, ECHO without concept-slot processing, and the GRU baseline. JSON reports are uploaded as a workflow artifact.

## Project layout

- `src/echo/model.py` — recurrent neural field and concept activations.
- `src/echo/baseline.py` — conventional byte-level GRU baseline.
- `src/echo/data.py` — UTF-8 byte encoding and next-byte batch sampling.
- `src/echo/train.py` — ECHO training and checkpoint utilities.
- `src/echo/experiment.py` — shared training, document split, held-out evaluation, multi-seed comparison CLI.
- `src/echo/ablation.py` — paired component ablations and `echo-ablate` CLI.
- `scripts/prepare_gutenberg.py` — downloads and splits the Alice corpus by chapter.
- `scripts/prepare_oz.py` — downloads and splits The Wonderful Wizard of Oz by chapter.
- `tests/` — model, data, training, baseline, dataset-preparation, and experiment tests.
- `research/` — architecture, experiment plans, and recorded results.

## Important limitations

- Concept slots are learned latent vectors, not guaranteed human-interpretable concepts.
- The first version has a fixed maximum number of slots; automatic node creation, merging, and pruning are not implemented.
- The objective is next-byte prediction. Curiosity, semantic understanding, and autonomous experimentation are future research questions, not current capabilities.
- Text-only training does not ground language in physical experience.
- Two books are still a very small benchmark. Results must be replicated on more authors, genres, and independently sourced corpora.
