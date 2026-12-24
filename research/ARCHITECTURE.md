# ECHO Neural Field: Architecture Proposal v0.1

## 1. Research question

Can a single, continuously stateful neural system learn useful linguistic representations and relationships from raw English text, without being given explicit grammatical labels or a pretrained language model?

This is an experimental question, not an assumed result.

## 2. Core design

ECHO's initial model is a **recurrent neural field with an adaptive concept graph**.

It is one shared trainable system. The graph is an internal representation used by the recurrent model, not a separate agent or hand-written behavior controller.

### Main parts

1. **Input encoder** — converts raw text into byte-level symbols. Byte-level input avoids a pretrained tokenizer and can represent any UTF-8 text.
2. **Persistent recurrent state** — carries context forward through a sequence instead of restarting at each token.
3. **Concept field** — a set of learned latent vectors. Each active node can participate in representing recurring patterns.
4. **Adaptive relationships** — trainable connections let information pass between concept nodes.
5. **Prediction head** — predicts upcoming text symbols as one self-supervised training signal.
6. **Experience traces** — later versions may store compressed sequence representations for retrieval and consolidation.

## 3. Processing cycle

For each input symbol:

1. Encode the symbol.
2. Combine it with the previous recurrent state.
3. Activate relevant concept nodes.
4. Pass information through learned node relationships.
5. Update the shared recurrent state.
6. Produce predictions and internal activations.
7. Compare predictions with the actual next symbol and update parameters during training.

The recurrent state is reset at document boundaries during the first controlled experiments. Later experiments can test longer-lived state.

## 4. Dynamic structure

The first prototype should use a bounded pool of concept slots. Slots can be activated as the model needs additional representational capacity. This is safer and easier to optimize than repeatedly resizing neural parameters during training.

The prototype should support:
- activating an unused concept slot;
- tracking node usage and activation;
- learning connection strengths;
- inspecting active nodes and graph connectivity.

Automatic node creation, merging, and pruning are research hypotheses. They should not be added until measurements show when they help. A bounded capacity also makes CPU experiments predictable.

## 5. Learning objectives

Start with next-byte prediction as the baseline objective. Add objectives one at a time:

- **Context prediction:** predict information about nearby text.
- **Masked reconstruction:** reconstruct deliberately hidden spans.
- **Relationship consistency:** encourage representations of recurring relations to be useful across different examples.

Do not combine every objective immediately. Ablation experiments must show whether each objective improves generalization.

## 6. What is not assumed

- Prediction error is not automatically curiosity.
- A latent node is not automatically a human-like concept.
- Fluent output is not proof of understanding.
- Surprise is not the same as meaningful uncertainty.
- Text-only learning does not provide complete grounding in the physical world.

These are hypotheses to investigate through probes, controlled tests, and later interaction with an environment.

## 7. First evaluation criteria

The first prototype is successful if it:
- runs on CPU with a small configuration;
- trains reproducibly on a tiny English corpus;
- reduces held-out byte-level loss relative to an untrained model;
- can save and reload checkpoints;
- exposes recurrent states, concept activations, and learned connections for inspection;
- passes unit tests for shapes, state handling, and checkpoint round trips.

After that, compare it against a similarly sized GRU language model. This determines whether the concept field adds value beyond ordinary recurrence.

## 8. Proposed implementation sequence

1. Implement the recurrent field and inspectable activations.
2. Add a byte-level dataset loader and training loop.
3. Add deterministic tests and checkpointing.
4. Establish a small GRU baseline.
5. Run ablations for concept slots and adaptive relationships.
6. Only then investigate online learning and experience consolidation.
