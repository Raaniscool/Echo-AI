# Architecture register

This register turns the brainstorm into testable first-pass implementations. These are prototypes, not demonstrations of general intelligence or natural-language competence.

## Shared contract

Every implementation accepts the same one-hot sequence tensor, returns class scores, and sees the same train/test samples. No model receives the task formula directly.

## Implementations

### BASELINE — conventional MLP
A one-hidden-layer ReLU multilayer perceptron trained by minibatch backpropagation. It is the conventional neural baseline, not a deliberately weak straw man.

### CELL — cellular intelligence
A fixed-size ring of recurrent cells. At each sequence step, a cell combines its previous state, its two local neighbors, and the current token signal. A ridge readout is trained on pooled states. The recurrent cellular dynamics are fixed in this first prototype.

### AION — associative intelligence
Stores a bounded set of training examples and retrieves labels from nearest neighbors. This is a non-neural associative-memory baseline. It trades training cost for memory and inference work.

### CTA — continuous thought architecture
A recurrent reservoir accumulates sequence information in a bounded state. A linear readout is trained on the final and mean states. The recurrence is fixed in this first prototype; later work can compare learned recurrent weights.

### PIA — predictive intelligence
Uses a low-rank PCA representation as a compact reconstruction-oriented latent state, followed by a trained readout. This is a simple predictive-representation proxy, not a full hierarchical predictive-coding system.

### MEA — modular evolution
Clusters training representations, then fits a local linear expert for each cluster. At inference, the nearest cluster selects the expert. The router is unsupervised in this version; learned routing is a later milestone.

### MFI — memory-first intelligence
Combines a global ridge predictor with a bounded nearest-example memory. The model blends parametric scores and retrieved label votes.

### RPI — recursive program intelligence
Uses a fixed bank of randomized nonlinear feature transforms and trains a readout over the resulting features. It is a proxy for reusable computational primitives only. It does not yet invent, edit, or compose executable programs.

### SOCF — self-organizing concept field
Trains a small 2-D self-organizing map on inputs, then associates each map node with observed labels. It tests whether a topology-preserving representation helps this task.

### EDI — event-driven intelligence
Uses an online multiclass perceptron. Updates occur only when the current prediction is wrong, and only active input features are modified. This tests sparse error-triggered learning, not neuromorphic hardware execution.

## Interpretation limits

- CELL and CTA are reservoir-style systems whose readouts learn; their recurrent dynamics are not end-to-end trained.
- AION and MFI are memory-heavy and should not be judged by accuracy alone.
- PIA and RPI are proxy implementations, not complete realizations of the original ideas.
- SOCF includes a supervised label-association step.
- This benchmark's synthetic task is narrow. It cannot establish language understanding or broad reasoning.
