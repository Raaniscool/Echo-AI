# ECHO concept-slot probing experiment

## Research question

After training on English text, how are ECHO's learned concept slots allocated on held-out passages? Do slots show broad usage, concentration, changing activation patterns across passages, or redundant value vectors?

## Method

The echo-probe command trains a fresh ECHO model for each paired seed on the existing Alice and Wizard of Oz training splits. It then streams each held-out validation passage through the model while carrying recurrent state between chunks. It records:

- Per-slot selection frequency and mean activation mass.
- Normalized entropy of aggregate slot usage and its effective-slot count (exp(entropy)).
- Mean entropy of the sparse per-token activation distribution.
- Mean pairwise Jensen-Shannon divergence between aggregate slot usage in four consecutive validation segments.
- Mean absolute off-diagonal cosine similarity between learned concept value vectors.

Five seeds, 250 updates, batch size 8, sequence length 64, and AdamW at 0.003 match the previous benchmark settings.

## Interpretation

These are diagnostics, not semantic labels. Selection frequency says how often a slot is among the top-k selected slots; activation mass measures its average softmax weight. Effective-slot count summarizes how concentrated aggregate usage is. Segment divergence indicates that slot allocation changes across parts of the held-out text, but does not show that those parts correspond to meaningful semantic categories. Vector cosine similarity is only a geometric redundancy check.

Slot IDs are not aligned across independently initialized seeds. Do not average slot 0 from different runs as if it were the same learned feature. Compare distributions and aggregate diagnostics across seeds instead.

## Reproduction

Prepare Alice and Oz using the existing scripts, then run:

    echo-probe --alice-train /tmp/echo-alice/train.txt --alice-validation /tmp/echo-alice/validation.txt --oz-train /tmp/echo-oz/train.txt --oz-validation /tmp/echo-oz/validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --segments 4 --output results/concept-probe-results.json

## Limitations and next step

The probe observes allocation statistics, not what a slot means. A stronger follow-up would test whether slot activations predict independently labeled linguistic properties on held-out data, and whether ablating individual high-use slots selectively harms those properties. Such tests need carefully designed labels and controls; do not assign human-readable meanings by inspecting a few examples.
