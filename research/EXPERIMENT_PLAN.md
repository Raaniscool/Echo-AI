# ECHO vs GRU: Controlled Byte-Level Language Experiment

## Research question

Does ECHO's learned concept field improve held-out next-byte prediction enough to justify its extra structure and compute, compared with a conventional recurrent model?

## Comparison controls

- Both models consume UTF-8 bytes directly. No pretrained tokenizer or embeddings.
- Both use the same training text, held-out validation text, sampled byte windows, AdamW optimizer, learning rate, batch size, sequence length, number of updates, and seed.
- The GRU baseline uses hidden size 130, matching default ECHO parameter count within 1%.
- Each seed is a paired comparison: ECHO and GRU are both initialized and trained using that seed.
- Alice is split by chapter: first ten chapters train, final two validate.
- Wizard of Oz is split by chapter: first nineteen chapters train, final five validate.

## Reproduce Alice

```bash
python scripts/prepare_gutenberg.py --output-dir /tmp/echo-alice --validation-chapters 2
echo-compare /tmp/echo-alice/train.txt --validation-file /tmp/echo-alice/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/alice-five-seed.json
```

Dataset: *Alice's Adventures in Wonderland* by Lewis Carroll, Project Gutenberg ebook #11. Project Gutenberg identifies it as public domain in the USA. The script downloads it at runtime; the book text is not committed to this repository.

## Reproduce Wizard of Oz

```bash
python scripts/prepare_oz.py --output-dir /tmp/echo-oz --validation-chapters 5
echo-compare /tmp/echo-oz/train.txt --validation-file /tmp/echo-oz/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/oz-five-seed.json
```

Dataset: *The Wonderful Wizard of Oz* by L. Frank Baum, Project Gutenberg ebook #55. Project Gutenberg identifies it as public domain in the USA. The first nineteen chapters are training; the final five are held out. The text is downloaded at runtime and is not committed to the repository.

## Results so far

| Corpus | ECHO mean validation loss | GRU mean validation loss | ECHO reduction |
|---|---:|---:|---:|
| Alice | 1.7784 | 1.9601 | 9.27% |
| Wizard of Oz | 1.7548 | 1.9385 | 9.47% |

Each result uses five paired seeds. ECHO was better in all five seeds on each book. See [ALICE_BENCHMARK.md](ALICE_BENCHMARK.md) and [OZ_BENCHMARK.md](OZ_BENCHMARK.md) for detailed results.

For Wizard of Oz, mean training time was 7.35 seconds for ECHO and 1.89 seconds for GRU on the same GitHub Actions runner, about 3.88 times slower. Timings depend on hardware and implementation.

These are encouraging, consistent results across two authors and genres, but two books are still a small benchmark. Both are public-domain fiction with contiguous chapter holdouts. The results are not evidence of semantic understanding, curiosity, agency, or human-like cognition.

## Metrics

- Trainable parameter count and relative difference.
- Initial and final sampled training cross-entropy.
- Held-out mean byte-level cross-entropy (nats per byte).
- Wall-clock training time on the same machine.
- Mean and standard deviation across seeds.
- Per-seed paired differences, to check whether an average hides inconsistent results.

Lower held-out cross-entropy is better. Training time is hardware-dependent. Do not compare timings across different machines as if they were architectural results.

## Component ablation experiment (implemented)

The `echo-ablate` command runs four paired configurations on each corpus: full ECHO, ECHO without relationship message passing, ECHO without concept-slot processing, and the plain GRU baseline. Each uses the same five seeds, optimizer, learning rate, training windows, sequence length, batch size, and update count. Disabled ECHO pathways are frozen and excluded from the reported trainable-parameter count. The recurrent core and prediction head remain unchanged. This is a component-removal study, not a perfectly parameter-matched comparison for every ablation; interpret differences as evidence about contribution, not definitive proof.

Reproduce both corpora after preparing them:

```bash
echo-ablate --alice-train /tmp/echo-alice/train.txt --alice-validation /tmp/echo-alice/validation.txt --oz-train /tmp/echo-oz/train.txt --oz-validation /tmp/echo-oz/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/ablation-results.json
```

## Next experiments

1. Compare learning curves at multiple training budgets, rather than relying on one final checkpoint.
2. Test more authors, genres, and independently sourced corpora with carefully controlled splits.
3. Inspect concept activations and determine whether they are stable and useful on held-out passages.
4. Investigate ECHO's extra runtime and optimize only after preserving a reproducible baseline.

## Interpretation limits

A lower validation cross-entropy means better next-byte prediction on these test distributions. It does not establish semantic understanding, agency, curiosity, or human-like cognition. Avoid treating model complexity or a small number of positive benchmarks as proof of progress.
