"""Gradient-based optimisers written from scratch (Unit I).

All share ``step(params, grads)`` and update ``params`` in place.
Batch GD vs SGD is a property of how the trainer feeds batches, not of
the update rule, so ``train()`` below takes a ``batch_size`` argument
(None = full batch).
"""
from __future__ import annotations

import numpy as np


class SGD:
    """Plain gradient descent update  w <- w - lr * g."""

    def __init__(self, lr=0.05):
        self.lr = lr

    def step(self, params, grads):
        for k in params:
            params[k] -= self.lr * grads[k]


class Momentum:
    """Heavy-ball momentum  v <- mu v - lr g ;  w <- w + v."""

    def __init__(self, lr=0.05, mu=0.9):
        self.lr, self.mu, self.v = lr, mu, {}

    def step(self, params, grads):
        for k in params:
            v = self.v.setdefault(k, np.zeros_like(params[k]))
            v *= self.mu
            v -= self.lr * grads[k]
            params[k] += v


class Nesterov:
    """Nesterov accelerated gradient (Sutskever et al. reformulation):
    v_new = mu v - lr g ;  w <- w - mu v + (1 + mu) v_new,
    equivalent to evaluating the gradient at the look-ahead point."""

    def __init__(self, lr=0.05, mu=0.9):
        self.lr, self.mu, self.v = lr, mu, {}

    def step(self, params, grads):
        for k in params:
            v = self.v.setdefault(k, np.zeros_like(params[k]))
            v_prev = v.copy()
            v *= self.mu
            v -= self.lr * grads[k]
            params[k] += -self.mu * v_prev + (1 + self.mu) * v


class Adam:
    """Adam, included as a modern reference point."""

    def __init__(self, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            m = self.m.setdefault(k, np.zeros_like(params[k]))
            v = self.v.setdefault(k, np.zeros_like(params[k]))
            m[:] = self.b1 * m + (1 - self.b1) * grads[k]
            v[:] = self.b2 * v + (1 - self.b2) * grads[k] ** 2
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "nesterov": Nesterov, "adam": Adam}


def accuracy(model, X, y) -> float:
    return float(((model.predict_proba(X) > 0.5) == y).mean())


def train(model, opt, X, y, Xv, yv, epochs=20, batch_size: int | None = 64, seed=0,
          augment=None) -> dict:
    """Mini-batch training loop. batch_size=None gives full-batch gradient descent."""
    rng = np.random.default_rng(seed)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    n = len(X)
    bs = n if batch_size is None else batch_size
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, bs):
            b = idx[s:s + bs]
            xb = augment(X[b], rng) if augment else X[b]
            _, d = model.loss(xb, y[b], train=True)
            model.backward(d)
            opt.step(model.params, model.grads)
        hist["train_loss"].append(model.loss(X, y, train=False)[0])
        hist["val_loss"].append(model.loss(Xv, yv, train=False)[0])
        hist["train_acc"].append(accuracy(model, X, y))
        hist["val_acc"].append(accuracy(model, Xv, yv))
    return hist
