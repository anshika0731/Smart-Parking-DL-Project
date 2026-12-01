"""Multilayer feed-forward network with hand-written backpropagation (Units I & III).

Layers expose ``forward(x, train)`` and ``backward(dout)``; gradients are stored
in ``grads`` with the same keys as ``params`` so any optimiser in
``optimizers.py`` can update them. Includes initialisation schemes, batch
normalisation, dropout and L2 regularisation for the ablation studies.
"""
from __future__ import annotations

import numpy as np

from smartpark.scratch.neurons import ACTIVATIONS, sigmoid


# ------------------------------------------------------------ initialisation
def init_weights(n_in: int, n_out: int, scheme: str, rng) -> np.ndarray:
    if scheme == "zeros":
        return np.zeros((n_in, n_out))
    if scheme == "normal":          # naive small Gaussian
        return rng.normal(0, 0.01, (n_in, n_out))
    if scheme == "large":           # deliberately too large -> saturation / exploding activations
        return rng.normal(0, 1.0, (n_in, n_out))
    if scheme == "xavier":          # Glorot: Var = 2/(n_in+n_out), good for tanh/sigmoid
        return rng.normal(0, np.sqrt(2 / (n_in + n_out)), (n_in, n_out))
    if scheme == "he":              # He: Var = 2/n_in, good for ReLU
        return rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
    raise ValueError(scheme)


# ------------------------------------------------------------------- layers
class Dense:
    def __init__(self, n_in, n_out, init="he", rng=None, name="dense"):
        rng = rng or np.random.default_rng(0)
        self.name = name
        self.params = {f"{name}.W": init_weights(n_in, n_out, init, rng), f"{name}.b": np.zeros(n_out)}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, x, train=True):
        self.x = x
        return x @ self.params[f"{self.name}.W"] + self.params[f"{self.name}.b"]

    def backward(self, dout):
        self.grads[f"{self.name}.W"] = self.x.T @ dout
        self.grads[f"{self.name}.b"] = dout.sum(0)
        return dout @ self.params[f"{self.name}.W"].T


class Activation:
    def __init__(self, kind="relu", name="act"):
        self.f, self.df = ACTIVATIONS[kind]
        self.name, self.params, self.grads = name, {}, {}

    def forward(self, x, train=True):
        self.z = x
        return self.f(x)

    def backward(self, dout):
        return dout * self.df(self.z)


class BatchNorm1d:
    """Batch normalisation with running statistics for inference."""

    def __init__(self, n, momentum=0.9, eps=1e-5, name="bn"):
        self.name, self.m, self.eps = name, momentum, eps
        self.params = {f"{name}.gamma": np.ones(n), f"{name}.beta": np.zeros(n)}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.run_mean, self.run_var = np.zeros(n), np.ones(n)

    def forward(self, x, train=True):
        g, b = self.params[f"{self.name}.gamma"], self.params[f"{self.name}.beta"]
        if train:
            mu, var = x.mean(0), x.var(0)
            self.run_mean = self.m * self.run_mean + (1 - self.m) * mu
            self.run_var = self.m * self.run_var + (1 - self.m) * var
        else:
            mu, var = self.run_mean, self.run_var
        self.xhat = (x - mu) / np.sqrt(var + self.eps)
        self.std = np.sqrt(var + self.eps)
        return g * self.xhat + b

    def backward(self, dout):
        g = self.params[f"{self.name}.gamma"]
        n = dout.shape[0]
        self.grads[f"{self.name}.gamma"] = (dout * self.xhat).sum(0)
        self.grads[f"{self.name}.beta"] = dout.sum(0)
        dxhat = dout * g
        return (n * dxhat - dxhat.sum(0) - self.xhat * (dxhat * self.xhat).sum(0)) / (n * self.std)


class Dropout:
    def __init__(self, p=0.5, rng=None, name="drop"):
        self.p, self.rng, self.name = p, rng or np.random.default_rng(0), name
        self.params, self.grads = {}, {}

    def forward(self, x, train=True):
        if not train or self.p == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)  # inverted dropout
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


# -------------------------------------------------------------------- losses
def bce_with_logits(logits, y):
    """Binary cross-entropy on raw scores; returns (loss, dL/dlogits)."""
    logits = logits.reshape(-1)
    loss = np.mean(np.maximum(logits, 0) - logits * y + np.log1p(np.exp(-np.abs(logits))))
    grad = (sigmoid(logits) - y) / len(y)
    return float(loss), grad.reshape(-1, 1)


def mse(pred, y):
    pred = pred.reshape(-1)
    return float(np.mean((pred - y) ** 2)), (2 * (pred - y) / len(y)).reshape(-1, 1)


# --------------------------------------------------------------------- model
class MLP:
    """Feed-forward network for binary occupancy classification (1 logit output)."""

    def __init__(self, n_in, hidden=(64, 32), activation="relu", init="he",
                 batchnorm=False, dropout=0.0, l2=0.0, seed=0):
        rng = np.random.default_rng(seed)
        self.layers, self.l2 = [], l2
        dims = [n_in, *hidden]
        for i in range(len(hidden)):
            self.layers.append(Dense(dims[i], dims[i + 1], init, rng, name=f"fc{i}"))
            if batchnorm:
                self.layers.append(BatchNorm1d(dims[i + 1], name=f"bn{i}"))
            self.layers.append(Activation(activation, name=f"act{i}"))
            if dropout > 0:
                self.layers.append(Dropout(dropout, rng, name=f"drop{i}"))
        self.layers.append(Dense(dims[-1], 1, "xavier" if init != "zeros" else "zeros", rng, name="out"))
        self.hyperparams = {"hidden": list(hidden), "activation": activation, "init": init,
                            "batchnorm": batchnorm, "dropout": dropout, "l2": l2}

    @property
    def params(self):
        return {k: v for l in self.layers for k, v in l.params.items()}

    @property
    def grads(self):
        return {k: v for l in self.layers for k, v in l.grads.items()}

    def n_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(self, x, train=True):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def backward(self, dout):
        for l in reversed(self.layers):
            dout = l.backward(dout)
        if self.l2:
            for l in self.layers:
                for k in l.params:
                    if k.endswith(".W"):
                        l.grads[k] = l.grads[k] + self.l2 * l.params[k]
        return dout

    def loss(self, x, y, train=True):
        logits = self.forward(x, train)
        loss, d = bce_with_logits(logits, y)
        if self.l2:
            loss += 0.5 * self.l2 * sum(np.sum(v ** 2) for k, v in self.params.items() if k.endswith(".W"))
        return loss, d

    def predict_proba(self, x):
        return sigmoid(self.forward(x, train=False).reshape(-1))

    def hidden_activations(self, x) -> list[np.ndarray]:
        outs = []
        for l in self.layers:
            x = l.forward(x, train=False)
            if isinstance(l, Activation):
                outs.append(x)
        return outs
