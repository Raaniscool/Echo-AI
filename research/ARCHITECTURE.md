# ECHO Neural Field: Architecture Proposal v0.1

## 1. Research question

Can a single, continuously stateful neural system learn useful linguistic representations and relationships from raw English text, without being given explicit grammatical labels or a pretrained language model?

This is an experimental question, not an assumed result.

## 2. Implemented prototype

The first implementation is a **recurrent neural field with a bounded adaptive concept bank**. It is one shared trainable model, not a set of independent agents.

### Components

1. **Byte encoder** — UTF-8 text is represented as byte IDs from 0 to 255. No pretrained tokenizer is required.
2. **Persistent recurrent state** — a GRU cell carries context forward across bytes and can be passed between calls to continue a stream.
3. **Concept keys and values** — trainable vectors form a bounded bank of latent representations.
4. **Sparse activation** — the current recurrent state queries the concept keys; only the top-k slots activate at each time step.
5. **Adaptive relationships** — a learned matrix mixes information between concept values before they contribute to the recurrent update.
6. **Prediction head** — predicts the next byte, providing the initial self-supervised learning signal.

## 3. Processing cycle

For each byte:

1. Embed the current byte.
2. Query the concept bank using the previous recurrent state.
3. Select the top-k concept slots.
4. Propagate concept information through learned relationships.
5. Combine the selected field context with the byte embedding.
6. Update the recurrent state.
7. Predict the next byte.

The final recurrent state can be passed to a later call. Training currently resets state for each sampled window to keep batches independent and avoid accidental state leakage between unrelated samples.

## 4. What is dynamic in v0.1?

The number of concept slots is bounded and fixed at model construction. Slot activation changes with context, and the slot vectors and relationship weights are learned through backpropagation.

Automatic node creation, merging, pruning, and online structural growth are **not implemented** in v0.1. These remain research hypotheses. A bounded bank makes the first model easier to optimize, inspect, and run on CPU.

## 5. Learning objective

The first and only implemented objective is next-byte cross-entropy. Later objectives may include masked reconstruction, context prediction, and relation consistency, but each must be introduced separately and evaluated through ablations.

## 6. What is not assumed

- Prediction error is not automatically curiosity.
- A latent slot is not automatically a human-like concept.
- Fluent output is not proof of understanding.
- Surprise is not the same as meaningful uncertainty.
- Text-only learning does not provide complete grounding in the physical world.

## 7. First evaluation criteria

The prototype should:
- run on CPU with a small configuration;
- train on a tiny English corpus;
- reduce held-out byte-level loss against an untrained model;
- save and reload checkpoints;
- expose recurrent states, concept activations, and learned connections;
- pass tests for shapes, state handling, gradients, and checkpoint round trips.

Compare it against a similarly sized GRU language model before claiming the concept field adds value beyond ordinary recurrence.
