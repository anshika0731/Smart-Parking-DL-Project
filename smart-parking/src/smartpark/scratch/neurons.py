"""Activation functions and classic neuron models (Unit I, Unit V step/tanh)."""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------- activations
def step(z):
    return (z >= 0).astype(float)


def sigmoid(z):
    # numerically stable split form
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def tanh(z):
    return np.tanh(z)


def relu(z):
    return np.maximum(z, 0)


def leaky_relu(z, a=0.01):
    return np.where(z > 0, z, a * z)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


ACTIVATIONS = {
    # name: (f, f'(z))  — derivative expressed in z
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (relu, lambda z: (z > 0).astype(float)),
    "leaky_relu": (leaky_relu, lambda z: np.where(z > 0, 1.0, 0.01)),
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
}


# ------------------------------------------------------------------ neurons
class McCullochPitts:
    """McCulloch-Pitts (1943) neuron: binary inputs, fixed weights, hard threshold.

    Any active inhibitory input vetoes firing (absolute inhibition).
    """

    def __init__(self, threshold: float, excitatory: list[int], inhibitory: list[int] | None = None):
        self.threshold = threshold
        self.exc = excitatory
        self.inh = inhibitory or []

    def __call__(self, x) -> int:
        x = np.asarray(x)
        if self.inh and x[self.inh].any():
            return 0
        return int(x[self.exc].sum() >= self.threshold)


def mcp_logic_gates() -> dict[str, dict[tuple, int]]:
    """Truth tables realised by single M-P neurons (AND, OR, NOT, AND-NOT)."""
    gates = {
        "AND": McCullochPitts(2, [0, 1]),
        "OR": McCullochPitts(1, [0, 1]),
        "A_AND_NOT_B": McCullochPitts(1, [0], [1]),
    }
    table = {}
    for name, n in gates.items():
        table[name] = {(a, b): n([a, b]) for a in (0, 1) for b in (0, 1)}
    table["NOT"] = {(a,): McCullochPitts(0, [], [0])([a]) for a in (0, 1)}
    return table


def mcp_parking_rule(edge_density: float, darkness: float, thresholds=(0.5, 0.5)) -> int:
    """Toy M-P occupancy rule on two binarised hand features: a car shows strong
    edges AND dark pixels (windshield). Illustrates why fixed thresholds fail on
    rain/shadow and motivates learned weights."""
    x = [int(edge_density > thresholds[0]), int(darkness > thresholds[1])]
    return McCullochPitts(2, [0, 1])(x)


class Perceptron:
    """Rosenblatt perceptron with step activation and the error-correction rule."""

    def __init__(self, n_in: int, lr: float = 0.1, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, n_in)
        self.b = 0.0
        self.lr = lr

    def predict(self, X):
        return step(X @ self.w + self.b)

    def fit(self, X, y, epochs: int = 20) -> list[float]:
        errs = []
        for _ in range(epochs):
            mistakes = 0
            for xi, yi in zip(X, y):
                e = yi - step(np.array([xi @ self.w + self.b]))[0]
                if e != 0:
                    self.w += self.lr * e * xi
                    self.b += self.lr * e
                    mistakes += 1
            errs.append(mistakes / len(X))
        return errs


class SigmoidNeuron:
    """Single sigmoid unit trained by gradient descent on binary cross-entropy (logistic regression)."""

    def __init__(self, n_in: int, lr: float = 0.5, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, n_in)
        self.b = 0.0
        self.lr = lr

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def fit(self, X, y, epochs: int = 50) -> list[float]:
        losses = []
        for _ in range(epochs):
            p = self.predict_proba(X)
            g = p - y  # dL/dz for BCE + sigmoid
            self.w -= self.lr * X.T @ g / len(X)
            self.b -= self.lr * g.mean()
            losses.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
        return losses
