# ECHO-AI

**ECHO** is an experimental project exploring a continuously stateful, experience-driven neural architecture.

The first research track is English language learning from raw text. The goal is not to build a conventional next-token model with a new name. We want to test whether a shared, recurrent neural field can develop useful internal representations of words, patterns, and relationships while learning to predict and explain language.

## Research principles

- One shared learned system, not a collection of hand-written behavioral controllers.
- Persistent recurrent state across a sequence of observations.
- Internal representations and relationships that can adapt during learning.
- Self-supervised learning from text before adding grounded sensory environments.
- Measurable claims: evaluate prediction, generalization, representation quality, and learning stability.

## Current status

**Stage:** Architecture research and prototype specification  
**Active branch:** `foundation/neural-field-v0.1`

No trained model or working language learner is claimed yet. The first milestone is a small, inspectable CPU-compatible prototype with reproducible tests.

## Research documents

- [Architecture proposal](research/ARCHITECTURE.md)
- [First experiment plan](research/EXPERIMENT_PLAN.md)

## Planned initial stack

- Python
- PyTorch
- Byte-level text input to avoid relying on a pretrained tokenizer
- Small CPU-friendly experiments
- Reproducible checkpoints and evaluation

## Important distinction

ECHO is a research experiment, not a claim that a new architecture is already more intelligent than transformers or other established models. Each proposed mechanism must earn its place through controlled experiments and comparisons against simple baselines.
