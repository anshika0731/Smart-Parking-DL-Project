"""Tensor mathematics sandbox (Unit II) on real parking patches.

Demonstrates tensor creation, broadcasting, inner/outer products, reshaping
and axis permutation, einsum expressions, SVD (eigen-patches, compression,
diagnostics) and numerical gradient checking — each with a visual output.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from smartpark.scratch.mlp import MLP


def to_features(X: np.ndarray, side: int) -> np.ndarray:
    """(N,H,W,3) uint8 patches -> (N, side*side) grey features in [0,1].

    Uses block averaging, i.e. pure reshape + mean (no image library):
    (N,H,W) -> (N,side,H/side,side,W/side) -> mean over block axes.
    """
    grey = X.astype(np.float32).mean(-1) / 255.0                     # (N,H,W)  channel reduction
    n, h, w = grey.shape
    fh, fw = h // side, w // side
    grey = grey[:, : side * fh, : side * fw]
    blocks = grey.reshape(n, side, fh, side, fw)                      # tensor reshape
    return blocks.mean(axis=(2, 4)).reshape(n, side * side)          # flatten


def standardize(Xtr, *others):
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6   # broadcasting (1,D) over (N,D)
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def tensor_demo(X: np.ndarray) -> dict:
    """Shape-traced walk-through of core tensor operations on a patch batch."""
    log = {}
    batch = X[:8].astype(np.float32) / 255.0                         # (B,H,W,C)
    log["creation"] = {"zeros": np.zeros((2, 3)).shape, "arange_reshape": np.arange(24).reshape(2, 3, 4).shape,
                       "random": np.random.default_rng(0).normal(size=(4, 4)).shape, "batch": batch.shape}
    nchw = batch.transpose(0, 3, 1, 2)                                # NHWC -> NCHW (PyTorch layout)
    log["permute"] = {"NHWC": batch.shape, "NCHW": nchw.shape, "contiguous_after_copy": np.ascontiguousarray(nchw).flags.c_contiguous}
    mean_c = batch.mean(axis=(0, 1, 2))                               # (C,)
    centred = batch - mean_c                                          # (B,H,W,C) - (C,)  broadcast
    log["broadcasting"] = {"batch": batch.shape, "channel_mean": mean_c.shape, "result": centred.shape,
                           "rule": "trailing dims aligned; size-1/missing dims stretched"}
    flat = batch.reshape(len(batch), -1)                              # (B, H*W*C)
    a, b = flat[0], flat[1]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))      # inner product
    log["inner_product"] = {"a.b": float(a @ b), "cosine_similarity_patch0_patch1": cos,
                            "gram_matrix_shape": (flat @ flat.T).shape, "outer_shape": np.outer(a[:5], b[:5]).shape}
    log["einsum"] = {"batched_matmul": np.einsum("bij,bjk->bik", batch[..., 0], batch[..., 1].transpose(0, 2, 1)).shape,
                     "per_patch_energy": np.einsum("bhwc,bhwc->b", batch, batch).round(2).tolist()}
    # programmatic expression: sigmoid(W x + b) computed with explicit tensor ops
    rng = np.random.default_rng(0)
    W, bias = rng.normal(0, 0.01, (flat.shape[1], 4)), np.zeros(4)
    log["expression_sigmoid_Wx_b"] = (1 / (1 + np.exp(-(flat @ W + bias)))).shape
    return log


def svd_analysis(F: np.ndarray, y: np.ndarray, side: int, out: Path | None = None) -> dict:
    """SVD of the centred patch matrix: spectrum, eigen-patches, rank-k compression, 2-D projection."""
    mu = F.mean(0)
    U, S, Vt = np.linalg.svd(F - mu, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    cum = np.cumsum(var)
    res = {"singular_values_top10": S[:10].round(3).tolist(),
           "explained_var_top10": var[:10].round(4).tolist(),
           "k_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
           "k_for_99pct": int(np.searchsorted(cum, 0.99) + 1)}
    recon_err = {}
    for k in (1, 5, 10, 25, 50):
        if k <= len(S):
            Fk = U[:, :k] * S[:k] @ Vt[:k] + mu
            recon_err[k] = float(np.mean((Fk - F) ** 2))
    res["reconstruction_mse"] = recon_err
    res["compression_ratio_k10"] = float(F.size / (10 * (F.shape[0] + F.shape[1] + 1)))
    proj = (F - mu) @ Vt[:2].T
    res["pc1_class_separation"] = float(abs(proj[y == 1, 0].mean() - proj[y == 0, 0].mean()) / (proj[:, 0].std() + 1e-9))
    if out is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].plot(cum[:60], marker=".")
        ax[0].axhline(0.9, ls="--", c="grey")
        ax[0].set(title="Cumulative explained variance", xlabel="k", ylabel="fraction")
        ax[1].scatter(proj[:, 0], proj[:, 1], c=y, s=4, cmap="coolwarm", alpha=0.6)
        ax[1].set(title="Patches on first 2 singular vectors (red=occupied)", xlabel="PC1", ylabel="PC2")
        k = min(10, len(S))
        recon = U[:6, :k] * S[:k] @ Vt[:k] + mu
        ax[2].imshow(np.concatenate([np.concatenate([F[:6].reshape(-1, side, side)[i] for i in range(6)], 1),
                                     np.concatenate([recon.reshape(-1, side, side)[i] for i in range(6)], 1)], 0), cmap="gray")
        ax[2].set(title=f"Top: original  Bottom: rank-{k} reconstruction")
        ax[2].axis("off")
        fig.tight_layout()
        fig.savefig(out / "svd_analysis.png", dpi=120)
        fig2, axs = plt.subplots(2, 8, figsize=(12, 3))
        for i, a in enumerate(axs.flat):
            a.imshow(Vt[i].reshape(side, side), cmap="RdBu")
            a.set_title(f"v{i+1}", fontsize=8)
            a.axis("off")
        fig2.suptitle("Eigen-patches (right singular vectors)")
        fig2.savefig(out / "eigen_patches.png", dpi=120)
        plt.close("all")
    return res


def numerical_grad_check(model: MLP, X: np.ndarray, y: np.ndarray, eps: float = 1e-5,
                         n_checks: int = 20, seed: int = 0) -> dict:
    """Compare backprop gradients against central finite differences.

    Relative error |g_a - g_n| / max(|g_a| + |g_n|, tiny) should be < 1e-6
    (with float64 and smooth activations).
    """
    rng = np.random.default_rng(seed)
    _, d = model.loss(X, y, train=True)
    model.backward(d)
    analytic = {k: v.copy() for k, v in model.grads.items()}
    params = model.params
    worst, errs = 0.0, {}
    for k, p in params.items():
        idx_list = [tuple(rng.integers(0, s) for s in p.shape) for _ in range(max(1, n_checks // len(params)))]
        e_k = []
        for idx in idx_list:
            old = p[idx]
            p[idx] = old + eps
            lp, _ = model.loss(X, y, train=True)
            p[idx] = old - eps
            lm, _ = model.loss(X, y, train=True)
            p[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = analytic[k][idx]
            # floor the denominator: biases feeding a BatchNorm have true gradient ~0,
            # where a pure relative error is meaningless
            e_k.append(abs(num - ana) / max(abs(num) + abs(ana), 1e-6))
        errs[k] = float(np.max(e_k))
        worst = max(worst, errs[k])
    return {"max_relative_error": worst, "per_param": errs, "passed": worst < 1e-4}
