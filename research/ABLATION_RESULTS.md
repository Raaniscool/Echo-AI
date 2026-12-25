# ECHO Component Ablation Results

Completed: 2026-12-24
Workflow: https://github.com/Raaniscool/Echo-AI/actions/runs/51660653496
Commit tested: 1e3062fc16440ff2945ca70386684caa9cd083dd

## Summary

Lower held-out byte-level cross-entropy is better. Each configuration was evaluated on five paired seeds (101, 202, 303, 404, 505), 250 updates, batch size 8, sequence length 64, AdamW, learning rate 0.003.

### Alice's Adventures in Wonderland

| Configuration | Mean validation CE | Std dev | Mean train time (s) | Trainable parameters |
|---|---:|---:|---:|---:|
| Full ECHO | 1.778431 | 0.012499 | 11.851 | 115,648 |
| No relationships | 1.778392 | 0.013933 | 10.004 | 115,072 |
| No concept slots | 1.782019 | 0.012904 | 5.618 | 107,008 |
| GRU baseline | 1.960133 | 0.025680 | 2.747 | 116,024 |

Paired seed comparison (other configuration loss minus full ECHO loss):
- No relationships: mean -0.000040; full ECHO lower on 4/5 seeds. The difference is effectively negligible at this scale.
- No concept slots: mean +0.003588; full ECHO lower on 5/5 seeds.
- GRU: mean +0.181701; full ECHO lower on 5/5 seeds.

### The Wonderful Wizard of Oz

| Configuration | Mean validation CE | Std dev | Mean train time (s) | Trainable parameters |
|---|---:|---:|---:|---:|
| Full ECHO | 1.754814 | 0.010493 | 12.150 | 115,648 |
| No relationships | 1.755634 | 0.010470 | 10.129 | 115,072 |
| No concept slots | 1.758223 | 0.010291 | 5.755 | 107,008 |
| GRU baseline | 1.938466 | 0.017941 | 2.822 | 116,024 |

Paired seed comparison (other configuration loss minus full ECHO loss):
- No relationships: mean +0.000820; full ECHO lower on 4/5 seeds. The effect is small.
- No concept slots: mean +0.003408; full ECHO lower on 5/5 seeds.
- GRU: mean +0.183651; full ECHO lower on 5/5 seeds.

## Interpretation

1. **Concept-slot pathway:** Removing concept slots slightly worsened validation loss on both books and all five paired seeds. This is consistent evidence that the pathway contributes under this particular small-model training setup. The effect is modest, not a dramatic improvement.
2. **Relationship message passing:** Removing relationships barely changed the result. On Alice, the no-relationships model had a marginally lower mean; on Oz, full ECHO had a marginally lower mean. The current evidence does not establish a meaningful benefit from relationship message passing.
3. **Overall architecture:** Full ECHO substantially outperformed the GRU baseline in this setup on both books. This does not establish general language superiority; the evaluation covers two public-domain fiction books, contiguous chapter holdouts, five seeds, and one short training budget.

## Important limitations

- The ablations are not parameter-matched. Disabled parameters are frozen and excluded from trainable parameter counts.
- The no-concept condition removes concept processing and supplies zero field context; it is a component-removal comparison, not an alternative architecture tuned to equal capacity.
- The tiny differences between full ECHO and no-relationships may be within ordinary experimental variability. Five seeds are not enough to make a strong claim about such a small effect.
- This evaluates next-byte prediction only. It does not demonstrate semantic understanding, grounded knowledge, curiosity, agency, or human-like cognition.
- ECHO is slower than the GRU baseline in these runs.

## Recommended next experiment

Prioritize testing the concept pathway at larger training budgets and on more varied, author-disjoint corpora. For relationships, redesign or scale the message-passing mechanism only after a more sensitive experiment shows a repeatable benefit. Add learning curves and confidence intervals, and repeat with more seeds before treating sub-0.001 differences as meaningful.
