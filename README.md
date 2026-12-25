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

Compare ECHO with the GRU baseline:

```bash
echo-compare train.txt --validation-file validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/five-seed.json
```

Prepare the two public-domain corpora locally:

```bash
python scripts/prepare_gutenberg.py --output-dir data/alice --validation-chapters 2
python scripts/prepare_oz.py --output-dir data/oz --validation-chapters 5
```

Probe learned concept-slot usage after preparing both corpora:

```bash
echo-probe --alice-train data/alice/train.txt --alice-validation data/alice/validation.txt --oz-train data/oz/train.txt --oz-validation data/oz/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --segments 4 --output results/concept-probe-results.json
```

The probe measures per-slot selection frequency and activation mass, aggregate usage entropy, effective slot count, activation entropy, changes in allocation across held-out segments, and similarity between learned value vectors. These are structural diagnostics, not evidence that slots have human-readable meanings. See `research/CONCEPT_PROBE_PLAN.md`.

- Alice: Project Gutenberg ebook #11, Lewis Carroll; first ten chapters train, final two validate.
- Wizard of Oz: Project Gutenberg ebook #55, L. Frank Baum; first nineteen chapters train, final five validate.

The corpus scripts download texts at runtime. GitHub Actions runs tests, five-seed comparisons, component ablations, and concept-slot probes on Alice and Oz, then runs frozen linguistic probes on Alice, Oz, and Darwin. JSON reports and source metadata are uploaded as a workflow artifact.
Run the frozen linguistic surface-feature experiment (also prepares a third, nonfiction corpus):

```bash
python scripts/prepare_darwin.py --output-dir data/darwin --validation-chapters 3
echo-linguistic-probe --alice-train data/alice/train.txt --alice-validation data/alice/validation.txt --oz-train data/oz/train.txt --oz-validation data/oz/validation.txt --darwin-train data/darwin/train.txt --darwin-validation data/darwin/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --probe-epochs 20 --output results/linguistic-probe-results.json
```

The probe predicts the category of the next byte from frozen concept activations, recurrent state, both combined, and a one-hot current-byte baseline. It reports accuracy, balanced accuracy, macro-F1, and per-class metrics. The targets are surface-byte categories, not semantic labels. See `research/LINGUISTIC_PROBE_PLAN.md`.


## Project layout

- `src/echo/model.py` — recurrent neural field and concept activations.
- `src/echo/baseline.py` — conventional byte-level GRU baseline.
- `src/echo/data.py` — UTF-8 byte encoding and next-byte batch sampling.
- `src/echo/train.py` — ECHO training and checkpoint utilities.
- `src/echo/experiment.py` — shared training, held-out evaluation, and comparison CLI.
- `src/echo/ablation.py` — paired component ablations and `echo-ablate` CLI.
- `src/echo/probe.py` — held-out concept-slot diagnostics and `echo-probe` CLI.\n- `src/echo/linguistic_probe.py` — frozen linear probes for next-byte surface categories.\n- `scripts/prepare_darwin.py` — public-domain science nonfiction corpus preparation.
- `scripts/` — public-domain corpus preparation.
- `tests/` — model, data, training, comparison, ablation, and probe tests.
- `research/` — architecture, experiment plans, and recorded results.

## Important limitations

- Concept slots are learned latent vectors, not guaranteed human-interpretable concepts.
- The first version has a fixed maximum number of slots; automatic node creation, merging, and pruning are not implemented.
- The objective is next-byte prediction. Curiosity, semantic understanding, and autonomous experimentation are future research questions, not current capabilities.
- Text-only training does not ground language in physical experience.
- Two books are still a very small benchmark. Results must be replicated on more authors, genres, and independently sourced corpora.


## Experimental architecture candidate benchmark

The existing ECHO Neural Field and GRU comparison remains the primary byte-level language experiment. A separate experimental suite now prototypes nine alternative architecture ideas alongside a conventional MLP baseline on controlled synthetic sequence tasks. These tests are an early architecture screen, not a replacement for the language benchmarks and not evidence of language understanding.

Install the existing project and test dependencies, then run:

~~~bash
echo-bench --task token_presence --train-size 2000 --test-size 600 --seed 42
echo-bench --task endpoint_sum --train-size 2000 --test-size 600 --seed 42
echo-bench --task parity --train-size 2000 --test-size 600 --seed 42
~~~

The suite records accuracy, fit time, prediction latency, stored numeric-state size (including memory exemplars), and serialized model size. See research/ARCHITECTURE_REGISTER.md, research/BENCHMARK_PROTOCOL.md, and research/ARCHITECTURE_BENCHMARK_ROADMAP.md. Several candidates are deliberately simplified first-pass proxies; each limitation is documented in the register.
