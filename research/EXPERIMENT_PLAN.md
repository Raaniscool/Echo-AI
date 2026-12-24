# ECHO vs GRU: Controlled Byte-Level Language Experiment

## Research question

Does ECHO's learned concept field improve held-out next-byte prediction enough to justify its extra structure and compute, compared with a conventional recurrent model?

## Comparison controls

- Both models consume UTF-8 bytes directly. No pretrained tokenizer or embeddings.
- Both use the same training text, held-out validation text, sampled byte windows, AdamW optimizer, learning rate, batch size, sequence length, number of updates, and seed.
- The GRU baseline uses hidden size 130, matching default ECHO parameter count within 1%.
- Each seed is a paired comparison: ECHO and GRU are both initialized and trained using that seed.
- Alice is split by chapter: first ten chapters train, final two validate.
- Wizard of Oz is split by chapter: first nineteen chapters train, final five validate. This is a distinct author and genre from Alice.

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

Dataset: *The Wonderful Wizard of Oz* by L. Frank Baum, Project Gutenberg ebook #55. Project Gutenberg identifies it as public domain in the USA. The first nineteen chapters are training; the final five are held out. The text is downloaded at runtime and is not committed to this repository.

## First result: Alice, five seeds

See [the Alice benchmark report](ALICE_BENCHMARK.md) for the full summary and interpretation.

- ECHO: mean held-out cross-entropy 1.7784 nats/byte (standard deviation 0.0125).
- GRU: mean held-out cross-entropy 1.9601 nats/byte (standard deviation 0.0257).
- ECHO's mean held-out cross-entropy was about 9.27% lower.
- ECHO had 115,648 trainable parameters; GRU had 116,024 (0.324% difference).
- Mean training time on the same GitHub Actions runner: ECHO 8.55 seconds, GRU 2.20 seconds. This is a hardware-specific measurement; ECHO was about 3.88 times slower.
- Every one of the five paired seeds favored ECHO on held-out loss.

This is encouraging evidence for this specific setup, not a general claim that ECHO is better. It is one novel, short book with one contiguous chapter split. The result could reflect corpus-specific effects, training dynamics, or other implementation details.

## Second experiment: Wizard of Oz

The second benchmark uses L. Frank Baum's fantasy-adventure novel, with a chapter-level holdout and the same five seeds and training configuration. Results will be recorded in [OZ_BENCHMARK.md](OZ_BENCHMARK.md) after CI completes. This is a useful cross-author/genre check, but still only one additional book.

## Metrics

- Trainable parameter count and relative difference.
- Initial and final sampled training cross-entropy.
- Held-out mean byte-level cross-entropy (nats per byte).
- Wall-clock training time on the same machine.
- Mean and standard deviation across seeds.
- Per-seed paired differences, to check whether an average hides inconsistent results.

Lower held-out cross-entropy is better. Training time is hardware-dependent. Do not compare timings across different machines as if they were architectural results.

## Next experiments

1. Inspect the Wizard of Oz results and compare the direction and size of the ECHO-vs-GRU gap with Alice.
2. Increase training updates and inspect learning curves, not just the final point.
3. Run ECHO ablations without relationship message passing and without concept slots.
4. Check whether concept activations remain stable and useful on held-out passages.
5. Only then consider larger corpora or additional learning objectives.

## Interpretation limits

A lower validation loss means better next-byte prediction on this test distribution. It does not establish semantic understanding, agency, curiosity, or human-like cognition. If the advantage disappears across different corpora or seeds, redesign the architecture rather than treating complexity as evidence of progress.
