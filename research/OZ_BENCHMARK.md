# Second Benchmark: ECHO vs GRU on The Wonderful Wizard of Oz

<badge>Benchmark pending</badge>

## Dataset and method

- Text: *The Wonderful Wizard of Oz*, L. Frank Baum, Project Gutenberg ebook #55.
- Genre: fantasy-adventure / children's fiction.
- Rights: Project Gutenberg identifies this ebook as public domain in the USA.
- Split: first nineteen chapters for training; final five chapters held out for validation.
- Both models use raw UTF-8 bytes, 250 optimizer updates, batch size 8, sequence length 64, and paired seeds 101, 202, 303, 404, and 505.
- The GRU baseline is parameter-matched to ECHO within 1%.
- Dataset text is downloaded at runtime and is not committed to the repository.

## Results

The benchmark will be recorded here after the GitHub Actions run completes. The JSON report and source note are uploaded as the workflow artifact.

## Interpretation

This second corpus tests whether the Alice result transfers to a different author and a different genre. It is still only one additional book, so even a consistent result would be preliminary evidence rather than proof of general superiority.

See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) for reproduction commands and controls.
