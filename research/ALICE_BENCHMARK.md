# Initial Benchmark: ECHO vs GRU on Alice

<badge>Completed 2026-12-24</badge>

## Result

Across five paired random seeds, ECHO achieved lower held-out byte-level cross-entropy than the parameter-matched GRU baseline on this dataset.

| Metric | ECHO | GRU |
|---|---:|---:|
| Trainable parameters | 115,648 | 116,024 |
| Mean validation cross-entropy | **1.7784** | 1.9601 |
| Validation loss standard deviation | 0.0125 | 0.0257 |
| Mean training time | 8.55 s | 2.20 s |
| Training time standard deviation | 0.28 s | 0.04 s |

ECHO's mean validation cross-entropy was approximately **9.27% lower**. All five paired seeds favored ECHO on validation loss. ECHO took approximately **3.88 times longer** to train on the same GitHub Actions runner.

## Individual seeds

| Seed | ECHO validation loss | GRU validation loss |
|---:|---:|---:|
| 101 | 1.7712 | 1.9770 |
| 202 | 1.7851 | 1.9700 |
| 303 | 1.7897 | 1.9557 |
| 404 | 1.7599 | 1.9805 |
| 505 | 1.7862 | 1.9174 |

## Dataset and method

- Text: *Alice's Adventures in Wonderland*, Lewis Carroll, Project Gutenberg ebook #11.
- Rights: Project Gutenberg identifies this ebook as public domain in the USA.
- Split: first ten chapters for training, final two chapters held out for validation.
- Training bytes: 127,388.
- Validation bytes: 23,079.
- Both models used raw UTF-8 bytes, 250 optimizer updates, batch size 8, sequence length 64, and the same paired seeds.
- Parameter count differed by only 0.324%.

## What this does and does not show

This is a promising initial result for ECHO's current implementation on one small, single-author corpus. It does **not** establish that ECHO is generally better at language learning. The validation chapters come from the same book and author, and the experiment uses a single training budget and optimizer configuration. ECHO's higher runtime cost is also significant.

The next test should use a different public-domain author and genre, then run ablations to determine whether concept slots and relationship message passing are responsible for the observed difference. We should also compare learning curves across training budgets before drawing stronger conclusions.

## Reproduction

See the commands in [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). The GitHub Actions run that produced this report is available at https://github.com/Raaniscool/Echo-AI/actions/runs/51648606214.
