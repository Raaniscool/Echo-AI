# ECHO-AI Architecture Benchmark

A CPU-first research laboratory for comparing compact learning architectures under controlled data and compute budgets.

## Current status

**Phase 1: benchmark foundation and reference prototypes.** This branch adds deterministic synthetic sequence tasks, a shared model interface, ten runnable reference implementations, a benchmark runner, and smoke tests. These are small research prototypes, not finished general-purpose language models.

The current tasks are synthetic sequence-classification problems. They validate the benchmark machinery and compare learning behavior, but do **not** establish language understanding.

## Architectures

| ID | Prototype | Operational implementation |
|---|---|---|
| BASELINE | Conventional neural network | Small trainable MLP |
| CELL | Cellular Intelligence | Local recurrent cellular reservoir with a trained readout |
| AION | Associative Intelligence | Similarity-based associative memory |
| CTA | Continuous Thought Architecture | Recurrent state reservoir with a trained readout |
| PIA | Predictive Intelligence | PCA reconstruction-oriented latent representation with a trained readout |
| MEA | Modular Evolution | Cluster-routed local linear experts |
| MFI | Memory-First Intelligence | Global linear predictor plus nearest-example memory |
| RPI | Recursive Program Intelligence | Fixed bank of randomized nonlinear feature programs plus a trained readout |
| SOCF | Self-Organizing Concept Field | Self-organizing map with supervised label association |
| EDI | Event-Driven Intelligence | Sparse online perceptron updated only on classification errors |

The implementations are deliberate approximations of the brainstormed concepts. For example, RPI does not yet discover or write programs, and CELL/CTA train their readouts rather than backpropagating through every recurrent connection. See the architecture register.

## Quick start

Python 3.10+ is recommended.

~~~bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install -e ".[dev]"
pytest
echo-bench --task endpoint_sum --train-size 2000 --test-size 600 --seed 42
~~~

The runner writes JSON and CSV reports to reports/latest by default.

Try the second task:

~~~bash
echo-bench --task parity --train-size 2000 --test-size 600 --seed 42
~~~

## Fair-comparison rules

- Every model receives the same train/test examples and input representation.
- Dataset generation and model initialization are seeded.
- Test data uses a separate random stream.
- No test examples are available during fitting.
- Reports include accuracy, fit time, prediction latency, serialized model size, and an estimate of stored numeric parameters.
- These first prototypes do not yet have matched FLOP budgets. Runtime comparisons are exploratory, not final scientific conclusions.
- Run several seeds before drawing conclusions.

## Phone target

The first milestone is correctness and comparable learning behavior on CPU. The next milestone is profiling the same models on an actual phone, including peak resident memory, energy use where measurable, and cold-start time. A small serialized model is not automatically a fast or energy-efficient model.

## Scope and caution

This is an experimental benchmark, not evidence that any candidate is more intelligent than an established model. Good performance on synthetic classification is only an early engineering signal. Results must be interpreted alongside task difficulty, training budget, model size, and multiple random seeds.
