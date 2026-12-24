# First Experiment: ECHO vs a Plain GRU on English Bytes

## Question

Does ECHO's learned concept field improve held-out next-byte prediction enough to justify its extra structure and compute, compared with a conventional recurrent model?

## Fair comparison controls

- Both models consume UTF-8 bytes directly. No pretrained tokenizer or embeddings.
- Both use the same document-level training/validation split, sampled byte windows, optimizer, learning rate, batch size, sequence length, number of updates, and random seed.
- Validation passages are held out as whole blank-line-delimited documents, not random neighboring bytes.
- The GRU baseline uses hidden size 130, matching the default ECHO parameter count within 1%. Exact counts and percentage difference are printed.
- Run multiple seeds for publishable conclusions. One run is only a smoke experiment.

## Run

```bash
pip install -e ".[test]"
echo-compare path/to/documents.txt --steps 200 --batch-size 8 --sequence-length 64 --output results/run-1.json
```

Input should contain multiple documents separated by blank lines. The final documents become validation data. Keep source/license notes with the dataset and do not train on copyrighted books or scraped material without permission.

## Reported metrics

- Trainable parameter count and relative difference.
- Initial and final sampled training cross-entropy.
- Held-out mean byte-level cross-entropy (nats per byte).
- Wall-clock training time on the same machine.
- Training updates and tokens per update.

Lower held-out cross-entropy is better. Training time is hardware-dependent. Do not compare timings across different machines as if they were architectural results.

## Interpretation limits

A lower validation loss means better next-byte prediction on this test distribution. It does not establish semantic understanding, agency, curiosity, or human-like cognition. If ECHO does not beat the simpler baseline consistently across seeds, simplify or redesign the field rather than treating complexity as evidence of progress.

## Next phases

1. Run at least five seeds on a small, clearly licensed corpus.
2. Add an ECHO ablation without relationship message passing.
3. Add an ECHO ablation without concept slots.
4. Probe whether concept activations carry stable information on held-out passages.
5. Only then consider larger corpora or additional learning objectives.
