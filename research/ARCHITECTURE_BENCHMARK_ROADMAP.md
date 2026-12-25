# Architecture benchmark roadmap

## Phase 1 — benchmark foundation
- [x] Define a shared model interface.
- [x] Add nine small reference prototypes and a conventional MLP baseline.
- [x] Add deterministic synthetic sequence tasks.
- [x] Record accuracy, fit time, inference latency, stored parameter count, and serialized size.
- [x] Add smoke tests and CI configuration.
- [x] Confirm the initial CI run passes and repair any failures.\n- [x] Complete a first 2,000-train / 600-test smoke benchmark for both initial tasks.

## Phase 2 — scientific validity
- [ ] Add validation splits and multi-seed aggregation with mean and standard deviation.
- [ ] Add held-out token-combination tests for compositional generalization.
- [ ] Add sequence-length extrapolation.
- [ ] Add incremental-learning and forgetting tests.
- [ ] Tune hyperparameters using validation data only.
- [ ] Normalize experiments by parameter, memory, and approximate compute budgets.

## Phase 3 — stronger implementations
- [ ] Train CELL and CTA recurrent dynamics end-to-end and compare against reservoir versions.
- [ ] Replace PIA's PCA proxy with iterative predictive-coding inference and learned generative connections.
- [ ] Replace RPI's fixed random feature bank with a learned, constrained program-construction mechanism.
- [ ] Learn MEA routing rather than using nearest-centroid routing.
- [ ] Evaluate sparse/event-driven execution on hardware where it has a real advantage.
- [ ] Test AION and MFI with memory caps and retrieval-latency budgets.

## Phase 4 — language and phone evaluation
- [ ] Add a documented, appropriately licensed small language dataset.
- [ ] Add next-token, masked-token, and controlled concept-composition tasks.
- [ ] Measure cold-start time, peak resident memory, model size, steady-state latency, and energy on a real phone.
- [ ] Repeat experiments across seeds and devices before naming a winner.

A candidate is not considered successful merely because it is smaller. It must show useful task performance under a clearly stated resource budget.
