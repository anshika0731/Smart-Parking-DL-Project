"""Bernoulli Restricted Boltzmann Machine trained with contrastive divergence (Unit III).

Energy E(v,h) = -b.v - c.h - v^T W h. Boltzmann learning updates weights by the
difference between data-driven and model-driven correlations:
    dW = eta (<v h>_data - <v h>_model)
The model term is approximated with k steps of Gibbs sampling (CD-k).
Contrast with error-correction learning: no target labels, no error signal —
the network learns a probability distribution over patches.
"""
from __future__ import annotations

import numpy as np

from smartpark.scratch.neurons import sigmoid


class RBM:
    def __init__(self, n_visible, n_hidden, seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(0, 0.01, (n_visible, n_hidden))
        self.b = np.zeros(n_visible)
        self.c = np.zeros(n_hidden)

    def p_h(self, v):
        return sigmoid(v @ self.W + self.c)

    def p_v(self, h):
        return sigmoid(h @ self.W.T + self.b)

    def sample(self, p):
        return (self.rng.random(p.shape) < p).astype(float)

    def free_energy(self, v) -> np.ndarray:
        return -v @ self.b - np.logaddexp(0, v @ self.W + self.c).sum(1)

    def cd_step(self, v0, lr=0.05, k=1):
        ph0 = self.p_h(v0)
        h = self.sample(ph0)
        for _ in range(k):
            vk = self.p_v(h)
            phk = self.p_h(vk)
            h = self.sample(phk)
        n = len(v0)
        self.W += lr * (v0.T @ ph0 - vk.T @ phk) / n
        self.b += lr * (v0 - vk).mean(0)
        self.c += lr * (ph0 - phk).mean(0)
        return float(np.mean((v0 - vk) ** 2))

    def fit(self, V, epochs=10, batch=64, lr=0.05, k=1) -> dict:
        hist = {"recon_error": [], "free_energy": []}
        for _ in range(epochs):
            errs = []
            for s in range(0, len(V), batch):
                errs.append(self.cd_step(V[s:s + batch], lr, k))
            hist["recon_error"].append(float(np.mean(errs)))
            hist["free_energy"].append(float(self.free_energy(V[:500]).mean()))
        return hist

    def transform(self, V):
        return self.p_h(V)
