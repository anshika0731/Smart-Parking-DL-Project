"""Classical learning rules (Unit III), applied to parking patches.

* Hebbian (dw = eta * y * x)            — unsupervised, correlational, unstable without normalisation
* Modified Hebbian / Oja's rule         — self-normalising, converges to the first principal component
* Sanger's generalised Hebbian (GHA)    — extracts several principal components
* Competitive (winner-take-all)         — unsupervised clustering / prototype learning (recognition)
* Error-correction (delta / Widrow-Hoff) — supervised, driven by (target - output)
* Hopfield network                      — associative memory: recall clean prototypes from noisy inputs
The Boltzmann/energy-based model lives in ``rbm.py``.
"""
from __future__ import annotations

import numpy as np


def hebbian(X, epochs=5, lr=1e-3, seed=0, normalise=False) -> tuple[np.ndarray, list[float]]:
    """Plain Hebb rule. Without normalisation ||w|| grows without bound."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, X.shape[1])
    norms = []
    for _ in range(epochs):
        for x in X[rng.permutation(len(X))]:
            y = w @ x
            w = w + lr * y * x
            if normalise:
                w /= np.linalg.norm(w) + 1e-12
            elif not np.isfinite(w).all() or np.linalg.norm(w) > 1e30:
                break
        norms.append(float(np.linalg.norm(w)))
        if not normalise and (not np.isfinite(norms[-1]) or norms[-1] > 1e30):
            norms[-1] = float("1e30")  # diverged: record the cap instead of inf/NaN
            break
    return w, norms


def oja(X, epochs=10, lr=1e-3, seed=0) -> tuple[np.ndarray, list[float]]:
    """Oja's rule: dw = eta * y * (x - y w). The decay term keeps ||w|| -> 1."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, X.shape[1])
    w /= np.linalg.norm(w)
    norms = []
    for _ in range(epochs):
        for x in X[rng.permutation(len(X))]:
            y = w @ x
            w += lr * y * (x - y * w)
        norms.append(float(np.linalg.norm(w)))
    return w, norms


def sanger(X, n_components=4, epochs=10, lr=1e-3, seed=0) -> np.ndarray:
    """Generalised Hebbian algorithm: dW = eta (y x^T - LT(y y^T) W)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, (n_components, X.shape[1]))
    for _ in range(epochs):
        for x in X[rng.permutation(len(X))]:
            y = W @ x
            W += lr * (np.outer(y, x) - np.tril(np.outer(y, y)) @ W)
    return W


def cosine(a, b) -> float:
    return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def competitive(X, k=4, epochs=10, lr=0.05, seed=0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Winner-take-all competitive learning: only the closest prototype moves toward x."""
    rng = np.random.default_rng(seed)
    W = X[rng.choice(len(X), k, replace=False)].copy()
    quant_err = []
    for ep in range(epochs):
        eta = lr * (1 - ep / epochs)
        for x in X[rng.permutation(len(X))]:
            j = np.argmin(((W - x) ** 2).sum(1))
            W[j] += eta * (x - W[j])
        d = ((X[:, None, :] - W[None]) ** 2).sum(-1)
        quant_err.append(float(d.min(1).mean()))
    assign = ((X[:, None, :] - W[None]) ** 2).sum(-1).argmin(1)
    return W, assign, quant_err


def cluster_purity(assign, y) -> float:
    total = 0
    for c in np.unique(assign):
        m = assign == c
        total += max((y[m] == 1).sum(), (y[m] == 0).sum())
    return float(total / len(y))


def delta_rule(X, y, epochs=20, lr=0.01, seed=0) -> tuple[np.ndarray, float, list[float]]:
    """Widrow-Hoff / LMS error-correction learning on a linear unit (targets in {-1,+1})."""
    rng = np.random.default_rng(seed)
    t = 2 * y - 1.0
    w, b = rng.normal(0, 0.01, X.shape[1]), 0.0
    mse = []
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            e = t[i] - (X[i] @ w + b)
            w += lr * e * X[i]
            b += lr * e
        mse.append(float(np.mean((t - (X @ w + b)) ** 2)))
    return w, b, mse


class Hopfield:
    """Binary (+1/-1) Hopfield network with Hebbian storage — associative recall."""

    def __init__(self, n):
        self.W = np.zeros((n, n))

    def store(self, patterns):
        P = np.asarray(patterns, float)
        self.W = P.T @ P / P.shape[1]
        np.fill_diagonal(self.W, 0)

    def energy(self, s) -> float:
        return float(-0.5 * s @ self.W @ s)

    def recall(self, s, steps=10, seed=0):
        rng = np.random.default_rng(seed)
        s = s.copy()
        energies = [self.energy(s)]
        for _ in range(steps):
            for i in rng.permutation(len(s)):  # asynchronous updates never increase energy
                s[i] = 1 if self.W[i] @ s >= 0 else -1
            energies.append(self.energy(s))
        return s, energies
