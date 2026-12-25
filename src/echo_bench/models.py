"""Ten compact reference prototypes with a shared fit/predict interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def _flat(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim < 2:
        raise ValueError("X must include sample and feature dimensions")
    return x.reshape(x.shape[0], -1)


def _targets(y, n_classes):
    out = np.zeros((len(y), n_classes), dtype=np.float32)
    out[np.arange(len(y)), np.asarray(y, dtype=np.int64)] = 1.0
    return out


def _ridge(a, y, alpha=1.0):
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    design = np.concatenate([a, np.ones((len(a), 1))], axis=1)
    gram = design.T @ design
    gram.flat[::len(gram) + 1] += alpha
    gram[-1, -1] -= alpha
    return np.linalg.solve(gram, design.T @ y).astype(np.float32)


def _scores(a, weights):
    design = np.concatenate([
        np.asarray(a, dtype=np.float32),
        np.ones((len(a), 1), dtype=np.float32),
    ], axis=1)
    return design @ weights


def _softmax(x):
    z = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(np.clip(z, -40.0, 40.0))
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


class BaseModel(ABC):
    name = "BASE"

    def __init__(self, *, seed=42):
        self.seed = int(seed)
        self.n_classes = 0

    @abstractmethod
    def fit(self, x, y):
        raise NotImplementedError

    @abstractmethod
    def predict_scores(self, x):
        raise NotImplementedError

    def predict(self, x):
        return np.argmax(self.predict_scores(x), axis=1)

    def stored_numeric_values(self):
        """Count numeric values held directly or inside list/tuple containers."""
        def count(value):
            if isinstance(value, np.ndarray):
                return int(value.size)
            if isinstance(value, (list, tuple)):
                return sum(count(item) for item in value)
            if isinstance(value, dict):
                return sum(count(item) for item in value.values())
            return 0
        return sum(count(value) for value in vars(self).values())


class BaselineMLP(BaseModel):
    """Conventional one-hidden-layer MLP trained by minibatch backpropagation."""
    name = "BASELINE"

    def __init__(self, *, seed=42, hidden=64, epochs=100, learning_rate=0.03, batch_size=64):
        super().__init__(seed=seed)
        self.hidden, self.epochs = hidden, epochs
        self.learning_rate, self.batch_size = learning_rate, batch_size

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        a = _flat(x)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.w1 = rng.normal(0, np.sqrt(2 / a.shape[1]), (a.shape[1], self.hidden)).astype(np.float32)
        self.b1 = np.zeros(self.hidden, dtype=np.float32)
        self.w2 = rng.normal(0, 0.03, (self.hidden, self.n_classes)).astype(np.float32)
        self.b2 = np.zeros(self.n_classes, dtype=np.float32)
        target = _targets(y, self.n_classes)
        for _ in range(self.epochs):
            order = rng.permutation(len(a))
            for start in range(0, len(a), self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = a[idx], target[idx]
                hidden = np.maximum(xb @ self.w1 + self.b1, 0.0)
                probs = _softmax(hidden @ self.w2 + self.b2)
                grad = (probs - yb) / len(idx)
                gw2, gb2 = hidden.T @ grad, grad.sum(axis=0)
                gh = (grad @ self.w2.T) * (hidden > 0)
                gw1, gb1 = xb.T @ gh, gh.sum(axis=0)
                self.w2 -= self.learning_rate * gw2
                self.b2 -= self.learning_rate * gb2
                self.w1 -= self.learning_rate * gw1
                self.b1 -= self.learning_rate * gb1
        return self

    def predict_scores(self, x):
        h = np.maximum(_flat(x) @ self.w1 + self.b1, 0.0)
        return _softmax(h @ self.w2 + self.b2)


class AIONAssociative(BaseModel):
    """Associative memory using exact nearest-neighbor retrieval."""
    name = "AION"

    def __init__(self, *, seed=42, memory_limit=1200, k=7):
        super().__init__(seed=seed)
        self.memory_limit, self.k = memory_limit, k

    def fit(self, x, y):
        a, y = _flat(x), np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        if len(a) > self.memory_limit:
            idx = np.linspace(0, len(a) - 1, self.memory_limit, dtype=int)
            a, y = a[idx], y[idx]
        self.memory, self.labels = a.copy(), y.copy()
        return self

    def predict_scores(self, x):
        a = _flat(x)
        result = np.zeros((len(a), self.n_classes), dtype=np.float32)
        k = min(self.k, len(self.memory))
        for start in range(0, len(a), 64):
            batch = a[start:start + 64]
            dist = ((batch[:, None, :] - self.memory[None, :, :]) ** 2).mean(axis=2)
            nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
            for row, ids in enumerate(nearest):
                weight = 1.0 / (np.sqrt(dist[row, ids]) + 1e-4)
                np.add.at(result[start + row], self.labels[ids], weight)
        return result / np.maximum(result.sum(axis=1, keepdims=True), 1e-12)


class CTARecurrent(BaseModel):
    """Continuous-state recurrent reservoir with a learned linear readout."""
    name = "CTA"

    def __init__(self, *, seed=42, state_size=64):
        super().__init__(seed=seed)
        self.state_size = state_size

    def _encode(self, x):
        x = np.asarray(x, dtype=np.float32)
        if not hasattr(self, "win"):
            rng = np.random.default_rng(self.seed)
            self.win = rng.normal(0, 0.5, (x.shape[2], self.state_size)).astype(np.float32)
            self.wrec = rng.normal(0, 1, (self.state_size, self.state_size)).astype(np.float32)
            self.wrec *= 0.75 / max(float(np.linalg.norm(self.wrec, ord=2)), 1e-6)
        win, wrec = self.win, self.wrec
        state = np.zeros((len(x), self.state_size), dtype=np.float32)
        states = []
        for t in range(x.shape[1]):
            state = np.tanh(0.55 * state + x[:, t, :] @ win + state @ wrec)
            states.append(state.copy())
        stacked = np.stack(states, axis=1)
        return np.concatenate([stacked[:, -1, :], stacked.mean(axis=1)], axis=1)

    def fit(self, x, y):
        y = np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.weights = _ridge(self._encode(x), _targets(y, self.n_classes), alpha=2.0)
        return self

    def predict_scores(self, x):
        return _scores(self._encode(x), self.weights)


class CELLReservoir(BaseModel):
    """Local recurrent cells communicate with their two ring neighbors."""
    name = "CELL"

    def __init__(self, *, seed=42, cells=48):
        super().__init__(seed=seed)
        self.cells = cells

    def _encode(self, x):
        x = np.asarray(x, dtype=np.float32)
        if not hasattr(self, "win"):
            rng = np.random.default_rng(self.seed)
            self.win = rng.normal(0, 0.65, (x.shape[2], self.cells)).astype(np.float32)
        win = self.win
        state = np.zeros((len(x), self.cells), dtype=np.float32)
        states = []
        for t in range(x.shape[1]):
            left, right = np.roll(state, 1, axis=1), np.roll(state, -1, axis=1)
            state = np.tanh(0.35 * state + 0.25 * left + 0.25 * right + x[:, t, :] @ win)
            states.append(state.copy())
        stacked = np.stack(states, axis=1)
        return np.concatenate([stacked[:, -1, :], stacked.mean(axis=1), stacked.max(axis=1)], axis=1)

    def fit(self, x, y):
        y = np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.weights = _ridge(self._encode(x), _targets(y, self.n_classes), alpha=3.0)
        return self

    def predict_scores(self, x):
        return _scores(self._encode(x), self.weights)


class PIAPredictive(BaseModel):
    """Low-rank reconstruction-oriented latent representation plus readout."""
    name = "PIA"

    def __init__(self, *, seed=42, latent_size=20):
        super().__init__(seed=seed)
        self.latent_size = latent_size

    def _encode(self, x):
        return (_flat(x) - self.mean) @ self.components.T

    def fit(self, x, y):
        a, y = _flat(x).astype(np.float64), np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.mean = a.mean(axis=0).astype(np.float32)
        _, _, vt = np.linalg.svd(a - self.mean, full_matrices=False)
        k = min(self.latent_size, vt.shape[0])
        self.components = vt[:k].astype(np.float32)
        self.weights = _ridge(self._encode(x), _targets(y, self.n_classes), alpha=2.0)
        return self

    def predict_scores(self, x):
        return _scores(self._encode(x), self.weights)


class MEALocalExperts(BaseModel):
    """K-means-routed local linear experts with a global fallback."""
    name = "MEA"

    def __init__(self, *, seed=42, experts=4, routing_steps=10):
        super().__init__(seed=seed)
        self.experts, self.routing_steps = experts, routing_steps

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        a, y = _flat(x), np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.global_weights = _ridge(a, _targets(y, self.n_classes), alpha=2.0)
        k = min(self.experts, len(a))
        self.centers = a[rng.choice(len(a), size=k, replace=False)].copy()
        for _ in range(self.routing_steps):
            assignment = np.argmin(((a[:, None, :] - self.centers[None, :, :]) ** 2).mean(axis=2), axis=1)
            for j in range(k):
                members = a[assignment == j]
                if len(members):
                    self.centers[j] = members.mean(axis=0)
        self.expert_weights = []
        for j in range(k):
            mask = assignment == j
            weights = _ridge(a[mask], _targets(y[mask], self.n_classes), alpha=4.0) if mask.sum() >= 2 else self.global_weights
            self.expert_weights.append(weights)
        return self

    def predict_scores(self, x):
        a = _flat(x)
        dist = ((a[:, None, :] - self.centers[None, :, :]) ** 2).mean(axis=2)
        assignment = np.argmin(dist, axis=1)
        result = np.empty((len(a), self.n_classes), dtype=np.float32)
        for j, weights in enumerate(self.expert_weights):
            mask = assignment == j
            if mask.any():
                result[mask] = _scores(a[mask], weights)
        return result


class MFIHybridMemory(BaseModel):
    """Global ridge predictor blended with bounded nearest-example memory."""
    name = "MFI"

    def __init__(self, *, seed=42, memory_limit=800, k=7):
        super().__init__(seed=seed)
        self.memory_limit, self.k = memory_limit, k

    def fit(self, x, y):
        a, y = _flat(x), np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.weights = _ridge(a, _targets(y, self.n_classes), alpha=3.0)
        idx = np.linspace(0, len(a) - 1, min(len(a), self.memory_limit), dtype=int)
        self.memory, self.labels = a[idx].copy(), y[idx].copy()
        return self

    def predict_scores(self, x):
        a = _flat(x)
        global_scores = _softmax(_scores(a, self.weights))
        memory_scores = np.zeros_like(global_scores)
        k = min(self.k, len(self.memory))
        for start in range(0, len(a), 64):
            batch = a[start:start + 64]
            dist = ((batch[:, None, :] - self.memory[None, :, :]) ** 2).mean(axis=2)
            nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
            for row, ids in enumerate(nearest):
                weight = 1.0 / (np.sqrt(dist[row, ids]) + 1e-4)
                np.add.at(memory_scores[start + row], self.labels[ids], weight)
        memory_scores /= np.maximum(memory_scores.sum(axis=1, keepdims=True), 1e-12)
        return 0.5 * global_scores + 0.5 * memory_scores


class RPIProgramBank(BaseModel):
    """Static randomized feature-program bank; not yet a program synthesizer."""
    name = "RPI"

    def __init__(self, *, seed=42, program_count=192):
        super().__init__(seed=seed)
        self.program_count = program_count

    def _features(self, x):
        a = _flat(x)
        projected = a @ self.program_weights + self.program_bias
        return np.concatenate([a, np.tanh(projected), np.cos(projected)], axis=1)

    def fit(self, x, y):
        a, y = _flat(x), np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(self.seed)
        self.n_classes = int(y.max()) + 1
        self.program_weights = rng.normal(0, 1 / np.sqrt(a.shape[1]), (a.shape[1], self.program_count)).astype(np.float32)
        self.program_bias = rng.uniform(-np.pi, np.pi, self.program_count).astype(np.float32)
        self.weights = _ridge(self._features(x), _targets(y, self.n_classes), alpha=4.0)
        return self

    def predict_scores(self, x):
        return _scores(self._features(x), self.weights)


class SOCFSelfOrganizing(BaseModel):
    """Small two-dimensional self-organizing map with label association."""
    name = "SOCF"

    def __init__(self, *, seed=42, side=4, epochs=6):
        super().__init__(seed=seed)
        self.side, self.epochs = side, epochs

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        a, y = _flat(x), np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        nodes = self.side * self.side
        self.codebook = a[rng.choice(len(a), size=nodes, replace=len(a) < nodes)].copy()
        coords = np.array([(i, j) for i in range(self.side) for j in range(self.side)])
        for epoch in range(self.epochs):
            rate = 0.35 * (1 - epoch / max(self.epochs, 1)) + 0.03
            radius = max(0.6, self.side / 2 * (1 - epoch / max(self.epochs, 1)))
            for idx in rng.permutation(len(a)):
                d = np.sum((self.codebook - a[idx]) ** 2, axis=1)
                bmu = int(np.argmin(d))
                grid_d = np.sum((coords - coords[bmu]) ** 2, axis=1)
                influence = np.exp(-grid_d / (2 * radius * radius)).astype(np.float32)
                self.codebook += rate * influence[:, None] * (a[idx] - self.codebook)
        dist = ((a[:, None, :] - self.codebook[None, :, :]) ** 2).mean(axis=2)
        bmus = np.argmin(dist, axis=1)
        self.label_counts = np.full((nodes, self.n_classes), 0.05, dtype=np.float32)
        for node, label in zip(bmus, y):
            self.label_counts[node, label] += 1
        self.label_probs = self.label_counts / self.label_counts.sum(axis=1, keepdims=True)
        return self

    def predict_scores(self, x):
        a = _flat(x)
        dist = ((a[:, None, :] - self.codebook[None, :, :]) ** 2).mean(axis=2)
        return self.label_probs[np.argmin(dist, axis=1)]


class EDIEventPerceptron(BaseModel):
    """Online perceptron updated only on mistakes and active input features."""
    name = "EDI"

    def __init__(self, *, seed=42, epochs=18, learning_rate=0.15):
        super().__init__(seed=seed)
        self.epochs, self.learning_rate = epochs, learning_rate

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        a, y = _flat(x), np.asarray(y, dtype=np.int64)
        self.n_classes = int(y.max()) + 1
        self.weights = np.zeros((a.shape[1] + 1, self.n_classes), dtype=np.float32)
        augmented = np.concatenate([a, np.ones((len(a), 1), dtype=np.float32)], axis=1)
        for _ in range(self.epochs):
            for idx in rng.permutation(len(a)):
                scores = augmented[idx] @ self.weights
                predicted, actual = int(np.argmax(scores)), int(y[idx])
                if predicted != actual:
                    active = np.flatnonzero(augmented[idx])
                    self.weights[active, actual] += self.learning_rate * augmented[idx, active]
                    self.weights[active, predicted] -= self.learning_rate * augmented[idx, active]
        return self

    def predict_scores(self, x):
        a = _flat(x)
        augmented = np.concatenate([a, np.ones((len(a), 1), dtype=np.float32)], axis=1)
        return augmented @ self.weights


MODEL_FACTORIES = {
    "BASELINE": BaselineMLP,
    "CELL": CELLReservoir,
    "AION": AIONAssociative,
    "CTA": CTARecurrent,
    "PIA": PIAPredictive,
    "MEA": MEALocalExperts,
    "MFI": MFIHybridMemory,
    "RPI": RPIProgramBank,
    "SOCF": SOCFSelfOrganizing,
    "EDI": EDIEventPerceptron,
}
