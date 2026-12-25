# Concept-slot probe results

## Run verification

- Workflow: [run 51734771500](https://github.com/Raaniscool/Echo-AI/actions/runs/51734771500)
- Result: successful; all 12 workflow steps completed, including automated tests, both corpus comparisons, ablations, concept probes, and artifact upload.
- Commit tested: `6c9db874ec7670f7a4e34b8f460fd07d19058c06`.
- Artifact: `echo-gru-two-corpus-benchmarks`, artifact ID `17829606886`.
- Probe: five seeds (101, 202, 303, 404, 505), 250 updates, batch 8, sequence length 64, AdamW at 0.003, four validation segments.
- Each run analyzed 23,078 held-out bytes for Alice and 25,688 for Wizard of Oz.

## Aggregate results

Values are mean across five independently initialized runs; SD is across seeds.

| Metric | Alice | Wizard of Oz |
|---|---:|---:|
| Normalized aggregate slot-usage entropy (0 to 1) | 0.715 ± 0.069 | 0.752 ± 0.042 |
| Effective slots (exp of usage entropy) | 9.88 ± 2.04 | 11.00 ± 1.50 |
| Mean per-token activation entropy (nats) | 1.356 ± 0.007 | 1.357 ± 0.011 |
| Maximum possible per-token entropy (ln 4) | 1.386 | 1.386 |
| Mean pairwise segment JS divergence (nats) | 0.000515 ± 0.000125 | 0.000361 ± 0.000051 |
| Mean absolute off-diagonal value-vector cosine | 0.164 ± 0.020 | 0.141 ± 0.009 |
| Mean training time per seed (seconds) | 18.19 | 17.89 |

## What the measurements suggest

1. **Aggregate usage is concentrated.** There are 24 available slots, but the effective number of slots is around 10 to 11. This is not total collapse to one slot, but the slots do not contribute equally over the full validation corpus.
2. **Per-token routing is close to uniform among the four selected slots.** The mean per-token activation entropy is about 1.356 nats, close to the maximum of ln(4) = 1.386. Once four slots are selected, their weights are generally fairly similar rather than one slot overwhelmingly dominating.
3. **Allocation barely changes across consecutive validation segments.** The pairwise Jensen-Shannon divergence is very small in both books. Under this training setup, aggregate slot allocation looks quite stationary across the four contiguous portions of each validation set. This does not prove that the same slots activate on every token; it says the overall usage distribution changes little between segments.
4. **Value vectors are not identical, but geometric separation is not semantic evidence.** Mean absolute pairwise cosine is around 0.14 to 0.16. The learned vectors are not all pointing in the same direction, but this alone does not establish distinct linguistic concepts.
5. **Slot identities vary between seeds.** The high-use slot indices differ substantially across independent runs. This is expected with independently initialized latent slots. Do not compare a particular slot index across seeds as if it had a fixed meaning.

## Important implementation detail

ECHO has 24 concept slots and selects top-k = 4 per token. The reported per-token activation entropy is therefore bounded above by ln(4), not ln(24). Selection frequency counts the fraction of validation positions at which each slot is among those four selected slots. Mean activation mass measures the average softmax weight.

## Conclusion

The probe finds a moderately distributed but concentrated slot bank, near-uniform weights among the selected four slots, very low segment-to-segment movement in aggregate allocation, and value vectors that are not geometrically identical. The current evidence is more consistent with a fairly stable learned routing/feature bank than with clearly differentiated, dynamically switching semantic concepts.

That is a useful diagnostic, but it is not a verdict on whether slots are useful. The earlier ablation results suggested that removing the concept pathway slightly worsened held-out byte prediction. This probe does not tell us what information the slots carry or why they help.

## Recommended next experiment

Do not immediately increase the slot count or add more architecture. First test whether the activations contain identifiable linguistic information:

- Define independently labeled held-out properties such as whitespace, punctuation, digit, capitalization, and selected word/character categories.
- Test whether slot activations predict these labels on held-out passages, against simple byte-frequency and recurrent-state baselines.
- Evaluate on a third author and a different text type, not just two contiguous chapter splits.
- Perform controlled slot ablations or activation interventions after training to see whether any detected property or prediction capability changes selectively.
- Keep slot IDs aligned only within a single trained model. For comparisons across seeds, use aggregate statistics or an explicit matching procedure.

A slot should only receive a human-readable label if its behavior is reproducible on held-out examples and supported by controlled tests. No semantic interpretation is established by this run.
