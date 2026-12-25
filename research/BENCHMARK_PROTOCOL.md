# Benchmark protocol

## Phase 1: pipeline validation

Two generated tasks are available:

- endpoint_sum: predict (first_token + last_token) mod 4.
- parity: predict whether the count of odd-valued tokens is even or odd.\n- token_presence: predict whether symbol zero appears anywhere in the sequence; this is a simple sanity task.

Each sample is a sequence of six symbols from a vocabulary of eight, represented as one-hot vectors. Train and test datasets are independently generated from separate deterministic seeds.

## Required records

For each architecture and seed, save task, seed, train size, test size, test accuracy, fit wall-clock time, prediction milliseconds per example, stored numeric-state value count (including memory exemplars and codebooks), serialized model size, and Python/NumPy/platform metadata.

## Fairness and known limitations

The first version gives every model the same examples and input representation, but it does not yet equalize floating-point operations, hyperparameter-search budget, memory budget, or training epochs. Some models are parametric; others store examples. Their wall-clock times therefore answer a practical prototype question, not a controlled compute-efficiency question.

Do not select a winner from one seed. Run several seeds and report mean and standard deviation. Add a validation split before hyperparameter tuning; never tune on the test set.

## Phase 2: stronger evaluation

Before making claims about language ability, add:
1. compositional generalization splits that withhold token combinations;
2. sequence-length extrapolation;
3. controlled forgetting and incremental-learning tests;
4. a small public language benchmark with documented licensing and preprocessing;
5. repeated-seed results and confidence intervals.

## Phase 3: mobile evaluation

On a real phone, measure cold start, steady-state latency, peak resident memory, model storage, and energy use where available. Record hardware, OS version, runtime, thread count, and thermal state. CPU-only and accelerator-backed results must be reported separately.
