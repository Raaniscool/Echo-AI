# First Experiment: Learning English from Raw Text

## Goal

Test whether ECHO's recurrent neural field can learn statistical and structural regularities in English from raw text, and whether its internal concept field contributes measurable benefits.

## Dataset strategy

Start with a small, legally usable English corpus:
- public-domain text where the source and license are clear;
- short, clean examples for debugging;
- a held-out set from different passages.

Keep train and evaluation splits separate by document, not by randomly splitting neighboring bytes. This reduces leakage.

Do not begin with a huge corpus. First verify the complete pipeline on a tiny dataset.

## Phase A: Pipeline sanity check

- Train on a handful of short sentences.
- Confirm the loss can decrease.
- Confirm the model can overfit the tiny training set.
- Save and reload a checkpoint.
- Verify deterministic evaluation.

Overfitting this tiny set is a debugging check, not evidence of general intelligence.

## Phase B: Generalization

- Train on a modest collection of English passages.
- Evaluate byte-level cross-entropy on held-out documents.
- Track training and validation loss.
- Inspect generated samples, but do not use fluency as the only metric.

## Phase C: Architecture comparison

Compare:
1. ECHO with recurrent state only.
2. ECHO with concept slots.
3. ECHO with concept slots and adaptive relationships.
4. A parameter-matched GRU baseline.

Keep data, training steps, and approximate parameter counts comparable.

## Phase D: Representation probes

Test whether internal activations carry information about:
- recurring word forms;
- local syntactic patterns;
- repeated semantic associations;
- simple relations such as agent-action and object-property.

Use held-out examples and simple probes. A successful probe shows information is present in activations; it does not prove human-like understanding.

## Metrics

- Held-out byte-level cross-entropy and perplexity.
- Learning curves and training stability.
- Parameter count and CPU training speed.
- Generalization to unseen passages.
- Concept activation sparsity and stability.
- Results of ablation experiments.

## Stop conditions

Pause and redesign if:
- validation loss does not improve over a trivial baseline;
- the concept graph collapses into a few always-active nodes;
- dynamic capacity changes destabilize training;
- the field performs no better than a simpler recurrent baseline.

The aim is to learn what works, not to defend the architecture if evidence contradicts it.
