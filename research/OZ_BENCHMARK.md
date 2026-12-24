# Second Benchmark: ECHO vs GRU on The Wonderful Wizard of Oz

<badge>Completed successfully</badge>

## Dataset and method

- Text: *The Wonderful Wizard of Oz*, L. Frank Baum, Project Gutenberg ebook #55.
- Genre: fantasy-adventure / children's fiction.
- Project Gutenberg identifies this ebook as public domain in the USA.
- Split: first nineteen chapters for training; final five chapters held out for validation.
- Both models use raw UTF-8 bytes, 250 optimizer updates, batch size 8, sequence length 64, and paired seeds 101, 202, 303, 404, and 505.
- ECHO: 115,648 trainable parameters. GRU: 116,024, a 0.324% difference.
- Dataset text is downloaded at runtime and is not committed to the repository.

## Results

<badge color="success">ECHO lower loss in all five seeds</badge>

| Metric | ECHO | GRU |
|---|---:|---:|
| Mean validation cross-entropy | **1.7548** | 1.9385 |
| Standard deviation | 0.0105 | 0.0179 |
| Mean final training loss | 1.7045 | 1.9151 |
| Mean training time | 7.35 s | 1.89 s |
| Parameters | 115,648 | 116,024 |

ECHO's mean validation cross-entropy was **9.47% lower** than the GRU's. All five paired seeds favored ECHO:

| Seed | ECHO validation loss | GRU validation loss |
|---:|---:|---:|
| 101 | 1.75127 | 1.94170 |
| 202 | 1.75682 | 1.96269 |
| 303 | 1.77022 | 1.92892 |
| 404 | 1.74116 | 1.94432 |
| 505 | 1.75460 | 1.91470 |

ECHO took about 3.88 times as long to train on this GitHub Actions runner. Wall-clock timing is hardware- and implementation-dependent.

## Interpretation

This is a second positive result on a different author and genre. The effect size is similar to the Alice benchmark (about 9.27% lower mean validation loss there, versus 9.47% here). This consistency is encouraging, but two books and five seeds per book are still a small benchmark. Both books are public-domain fiction, and each uses a contiguous chapter holdout. The result does not establish general language ability or human-like understanding.

The measurement is held-out next-byte prediction only. It does not show semantic understanding, curiosity, agency, or grounded knowledge.

## Reproduction

```bash
python scripts/prepare_oz.py --output-dir /tmp/echo-oz --validation-chapters 5
echo-compare /tmp/echo-oz/train.txt --validation-file /tmp/echo-oz/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/oz-five-seed.json
```

The workflow artifact contains the full JSON result and source notes. [View the successful GitHub Actions run](https://github.com/Raaniscool/Echo-AI/actions/runs/51649431659).

See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) for the shared controls and next experiments.
