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

Dataset: *The Wonderful Wizard of Oz* by L. Frank Baum, Project Gutenberg ebook #55. Project Gutenberg identifies this ebook as public domain in the USA. The first nineteen chapters are training; the final five are held out.

## Results so far

| Corpus | ECHO mean validation loss | GRU mean validation loss | ECHO reduction |
|---|---:|---:|---:|
| Alice | 1.7784 | 1.9601 | 9.27% |
| Wizard of Oz | 1.7548 | 1.9385 | 9.47% |

Each result uses five paired seeds. ECHO was better in all five seeds on each book. See [ALICE_BENCHMARK.md](ALICE_BENCHMARK.md) and [OZ_BENCHMARK.md](OZ_BENCHMARK.md) for detailed results.

These are encouraging results across two authors, but two books remain a very small benchmark. Both are public-domain fiction with contiguous chapter holdouts. The results are not evidence of semantic understanding, curiosity, agency, or human-like cognition.

## Component ablation experiment

The `echo-ablate` command compares full ECHO, ECHO without relationship message passing, ECHO without concept-slot processing, and the plain GRU baseline. This is a component-removal study, not a perfectly parameter-matched comparison for every ablation. See [ABLATION_RESULTS.md](ABLATION_RESULTS.md).

## Concept-slot probing experiment

The `echo-probe` command trains ECHO across five seeds on both existing corpora and measures held-out slot selection frequency, activation mass, aggregate usage entropy, effective slot count, per-token activation entropy, segment-level Jensen-Shannon divergence, and value-vector cosine similarity. Recurrent state is carried across validation chunks. Slot IDs are not aligned across seeds, so compare aggregate statistics rather than matching individual slot indices. These measurements are structural diagnostics, not semantic labels. See [CONCEPT_PROBE_PLAN.md](CONCEPT_PROBE_PLAN.md).

## Metrics and interpretation

Lower held-out cross-entropy is better. Training time is hardware-dependent. Concept usage statistics do not establish what a slot represents. Segment divergence measures allocation changes, not semantic stability. Vector similarity is a geometric diagnostic only.

A lower validation cross-entropy means better next-byte prediction on these test distributions. It does not establish semantic understanding, agency, curiosity, or human-like cognition. Avoid treating model complexity or a small number of positive benchmarks as proof of progress.


## Frozen linguistic surface-feature probe

A separate post-training diagnostic now evaluates whether concept activations and recurrent states make simple byte-level language categories linearly decodable. It predicts the category of the *next* byte from the current-byte representation, with comparisons against recurrent state alone, concept slots alone, their concatenation, current-byte identity, and a majority baseline. ECHO is frozen while the linear probes are fitted.

The experiment uses Alice, Wizard of Oz, and Darwin's *On the Origin of Species* (Project Gutenberg ebook #1228), adding science nonfiction and a third author. See [LINGUISTIC_PROBE_PLAN.md](LINGUISTIC_PROBE_PLAN.md) for categories, controls, and interpretation limits. These are surface-byte categories, not semantic or grammatical understanding.
