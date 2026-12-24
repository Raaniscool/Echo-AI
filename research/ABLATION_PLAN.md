# ECHO Component Ablation Study

## Question

Which implemented pathway contributes to ECHO's held-out next-byte prediction performance: the concept-slot pathway, learned relationship message passing, or neither?

## Conditions

1. **Full ECHO:** concept slots and relationship message passing enabled.
2. **No relationships:** concept slots remain active, but relationship message passing is bypassed.
3. **No concept slots:** concept query, activation, and value pathway is bypassed; the recurrent core receives a zero field-context vector.
4. **GRU baseline:** conventional byte-level GRU.

## Controls

- Both Alice and Wizard of Oz chapter-based train/validation splits.
- Paired seeds 101, 202, 303, 404, and 505.
- 250 updates, batch size 8, sequence length 64, AdamW, learning rate 0.003.
- Same training and evaluation code, same sampled byte-window seed per paired run.
- ECHO's recurrent core and output head remain unchanged across ablations.

## Important parameter-count note

The disabled concept and relationship parameters are frozen and excluded from the trainable-parameter count. Therefore, these are component-removal experiments, not parameter-matched comparisons for every ablation. The original full-ECHO versus GRU parameter-matched comparison remains the separate baseline result.

## Interpretation

Lower held-out byte cross-entropy is better. If removing a pathway consistently worsens validation loss across both corpora and seeds, that is evidence the pathway contributes under this training setup. If removing it has little effect, the added pathway may not justify its compute cost at this scale. If results vary by corpus, the pathway may interact with data characteristics.

This experiment measures next-byte prediction only. It does not establish semantic understanding, curiosity, agency, or human-like cognition. Review per-seed results and standard deviations, not only means.
