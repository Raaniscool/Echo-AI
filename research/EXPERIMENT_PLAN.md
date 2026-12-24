# ECHO vs GRU: Controlled Byte-Level Language Experiment

## Research question

Does ECHO's learned concept field improve held-out next-byte prediction enough to justify its extra structure and compute, compared with a conventional recurrent model?

## Comparison controls

- Both models consume UTF-8 bytes directly. No pretrained tokenizer or embeddings.
- Both use the same training text, held-out validation text, sampled byte windows, AdamW optimizer, learning rate, batch size, sequence length, number of updates, and seed.
- The GRU baseline uses hidden size 130, matching default ECHO parameter count within 1%.
- Each seed is a paired comparison: ECHO and GRU are both initialized and trained using that seed.
- The public-domain Alice dataset is split by chapter, not by paragraph or neighboring bytes. The first ten chapters are training; the final two chapters are held out.

## Reproduce the first benchmark

```bash
pip install -e ".[test]"
python scripts/prepare_gutenberg.py --output-dir /tmp/echo-alice --validation-chapters 2
echo-compare /tmp/echo-alice/train.txt --validation-file /tmp/echo-alice/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/alice-five-seed.json
```

Dataset: *Alice's Adventures in Wonderland* by Lewis Carroll, Project Gutenberg ebook #11. Project Gutenberg identifies it as public domain in the USA. The script downloads it at runtime; the book text is not committed to this repository.

## First result: Alice, five seeds

See [the benchmark report](ALICE_BENCHMARK.md) for the full summary and interpretation.

- ECHO: mean held-out cross-entropy 1.7784 nats/byte (standard deviation 0.0125).
- GRU: mean held-out cross-entropy 1.9601 nats/byte (standard deviation 0.0257).
- ECHO's mean held-out cross-entropy was about 9.27% lower.
- ECHO had 115,648 trainable parameters; GRU had 116,024 (0.324% difference).
- Mean training time on the same GitHub Actions runner: ECHO 8.55 seconds, GRU 2.20 seconds. This is a hardware-specific measurement; ECHO was about 3.88 times slower.
- Every one of the five paired seeds favored ECHO on held-out loss.

This is encouraging evidence for this specific setup, not a general claim that ECHO is better. It is one novel, short book with one contiguous chapter split. The result could reflect corpus-specific effects, training dynamics, or other implementation details.

## Metrics

- Trainable parameter count and relative difference.
- Initial and final sampled training cross-entropy.
- Held-out mean byte-level cross-entropy (nats per byte).
- Wall-clock training time on the same machine.
- Mean and standard deviation across seeds.

Lower held-out cross-entropy is better. Training time is hardware-dependent. Do not compare timings across different machines as if they were architectural results.

## Next experiments

1. Repeat on a second public-domain author and a different genre.
2. Increase training updates and inspect learning curves, not just the final point.
3. Run ECHO ablations without relationship message passing and without concept slots.
4. Check whether concept activations remain stable and useful on held-out passages.
5. Only then consider larger corpora or additional learning objectives.

## Interpretation limits

A lower validation loss means better next-byte prediction on this test distribution. It does not establish semantic understanding, agency, curiosity, or human-like cognition. If the advantage disappears across different corpora or seeds, redesign the architecture rather than treating complexity as evidence of progress.
