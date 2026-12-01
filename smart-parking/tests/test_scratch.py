"""Unit tests for the from-scratch NumPy fundamentals (Units I-III)."""
import numpy as np
import pytest

from smartpark.scratch import learning_rules as LR
from smartpark.scratch.mlp import MLP, BatchNorm1d, bce_with_logits
from smartpark.scratch.neurons import McCullochPitts, mcp_logic_gates, sigmoid
from smartpark.scratch.optimizers import OPTIMIZERS, accuracy, train
from smartpark.scratch.rbm import RBM
from smartpark.scratch.tensor_sandbox import numerical_grad_check, to_features


def blobs(n=400, d=10, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(float)
    X = rng.normal(0, 1, (n, d)) + (y[:, None] * 2 - 1) * 1.2
    return X, y


def test_mcp_gates():
    t = mcp_logic_gates()
    assert t["AND"] == {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 1}
    assert t["OR"] == {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 1}
    assert t["NOT"] == {(0,): 1, (1,): 0}
    assert McCullochPitts(1, [0], [1])([1, 1]) == 0  # absolute inhibition


def test_sigmoid_stable():
    z = np.array([-1000.0, 0.0, 1000.0])
    s = sigmoid(z)
    assert np.all(np.isfinite(s)) and s[1] == 0.5


@pytest.mark.parametrize("act,bn,l2", [("tanh", False, 0.0), ("sigmoid", True, 1e-2), ("tanh", True, 0.0)])
def test_gradient_check(act, bn, l2):
    X, y = blobs(32, 6)
    m = MLP(6, (8, 5), act, "xavier", batchnorm=bn, l2=l2, seed=1)
    res = numerical_grad_check(m, X, y, n_checks=60)
    assert res["passed"], res


def test_batchnorm_backward_numeric():
    rng = np.random.default_rng(0)
    bn = BatchNorm1d(4)
    x = rng.normal(size=(16, 4))
    w = rng.normal(size=(16, 4))
    bn.forward(x)
    dx = bn.backward(w)
    eps, num = 1e-6, np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp, xm = x.copy(), x.copy()
            xp[i, j] += eps; xm[i, j] -= eps
            num[i, j] = ((bn.forward(xp) * w).sum() - (bn.forward(xm) * w).sum()) / (2 * eps)
    assert np.allclose(dx, num, atol=1e-6)


def test_bce_matches_definition():
    z, y = np.array([2.0, -1.0, 0.3]), np.array([1.0, 0.0, 1.0])
    p = sigmoid(z)
    ref = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.isclose(bce_with_logits(z, y)[0], ref)


@pytest.mark.parametrize("opt", ["sgd", "momentum", "nesterov", "adam"])
def test_optimizers_learn(opt):
    X, y = blobs()
    m = MLP(10, (16,), "relu", "he", seed=0)
    lr = 1e-2 if opt == "adam" else 0.05
    h = train(m, OPTIMIZERS[opt](lr=lr), X[:300], y[:300], X[300:], y[300:], epochs=15, batch_size=32)
    assert h["train_loss"][-1] < h["train_loss"][0]
    assert accuracy(m, X[300:], y[300:]) > 0.9


def test_full_batch_gd():
    X, y = blobs()
    m = MLP(10, (8,), "tanh", "xavier")
    h = train(m, OPTIMIZERS["sgd"](lr=0.5), X, y, X, y, epochs=30, batch_size=None)
    assert h["train_loss"][-1] < 0.5 * h["train_loss"][0]


def test_zero_init_is_symmetric():
    m = MLP(10, (8,), "tanh", "zeros")
    acts = m.hidden_activations(blobs()[0])
    assert np.allclose(acts[0], 0)  # every hidden unit identical -> no symmetry breaking


def test_oja_finds_first_pc():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5)) @ np.diag([3, 1, 0.5, 0.3, 0.1])
    X -= X.mean(0)
    X /= np.linalg.norm(X, axis=1).mean()
    w, norms = LR.oja(X, epochs=5, lr=0.02)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    assert LR.cosine(w, Vt[0]) > 0.99
    assert abs(norms[-1] - 1) < 0.05


def test_plain_hebb_grows():
    X = np.random.default_rng(0).normal(size=(200, 4))
    _, norms = LR.hebbian(X, epochs=3, lr=0.05)
    assert norms[-1] > norms[0]


def test_competitive_and_hopfield():
    X, y = blobs(300, 4)
    _, assign, q = LR.competitive(X, k=2, epochs=5)
    assert q[-1] <= q[0] + 1e-9 and LR.cluster_purity(assign, y) > 0.8
    p = np.sign(np.random.default_rng(1).normal(size=(2, 64)))
    h = LR.Hopfield(64); h.store(p)
    noisy = p[0].copy(); noisy[:8] *= -1
    rec, e = h.recall(noisy)
    assert (rec == p[0]).mean() > 0.95 and e[-1] <= e[0]


def test_rbm_reduces_reconstruction():
    V = (np.random.default_rng(0).random((300, 16)) < np.linspace(0.1, 0.9, 16)).astype(float)
    hist = RBM(16, 8).fit(V, epochs=8, lr=0.1)
    assert hist["recon_error"][-1] < hist["recon_error"][0]


def test_to_features_shape():
    X = np.random.default_rng(0).integers(0, 255, (5, 32, 32, 3), dtype=np.uint8)
    F = to_features(X, 8)
    assert F.shape == (5, 64) and F.min() >= 0 and F.max() <= 1
