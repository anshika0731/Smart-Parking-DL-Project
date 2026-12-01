"""Visualising 2D and 3D convolution on parking-lot imagery (Units III-IV).

* 2D: hand-crafted kernels (Sobel, Laplacian, box blur) applied to a lot frame,
  with a naive loop implementation verified against ``F.conv2d``.
* Learned filters: first-layer kernels and feature maps of the trained ResNet-18.
* 3D: a spatio-temporal kernel (temporal derivative x spatial smoothing) slid
  over a stack of consecutive 5-minute frames lights up cars arriving/leaving —
  the same operation a 3D CNN learns for video.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from smartpark.data.pklot import load_manifest
from smartpark.utils import experiment_dir, get_logger, save_json, use_agg_backend

log = get_logger(__name__)

KERNELS = {
    "sobel_x": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "sobel_y": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "laplacian": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "box_blur": [[1 / 9] * 3] * 3,
}


def naive_conv2d(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Valid cross-correlation with explicit loops (what conv layers compute)."""
    kh, kw = k.shape
    H, W = img.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(img[i:i + kh, j:j + kw] * k)
    return out


def load_frames(cfg, n=6, size=(320, 180)):
    df, _ = load_manifest(cfg["paths"]["processed"])
    raw = Path(cfg["paths"]["raw"])
    g = df.sort_values("timestamp").groupby(["lot", "date"])
    # pick the lot-day with the largest occupancy change over n frames -> visible arrivals
    best, frames = -1, None
    for _, grp in g:
        if len(grp) < n:
            continue
        mid = len(grp) // 3
        sub = grp.iloc[mid:mid + n]
        change = sub.n_occupied.diff().abs().sum()
        if change > best:
            best, frames = change, sub
    return [np.asarray(Image.open(raw / p).convert("L").resize(size), np.float32) / 255 for p in frames.path], frames


def run(cfg) -> dict:
    use_agg_backend()
    import matplotlib.pyplot as plt

    out = experiment_dir(cfg, "conv_viz")
    figs = out / "figures"
    frames, meta = load_frames(cfg)
    img = frames[0]
    res = {}

    # --- 2D convolution with fixed kernels + naive-vs-library check
    x = torch.tensor(img)[None, None]
    fig, axs = plt.subplots(1, len(KERNELS) + 1, figsize=(16, 2.8))
    axs[0].imshow(img, cmap="gray"); axs[0].set_title("input"); axs[0].axis("off")
    for a, (name, k) in zip(axs[1:], KERNELS.items()):
        kt = torch.tensor(k, dtype=torch.float32)[None, None]
        y = F.conv2d(x, kt)[0, 0].numpy()
        a.imshow(y, cmap="gray"); a.set_title(name); a.axis("off")
    crop = img[:40, :40]
    diff = np.abs(naive_conv2d(crop, np.array(KERNELS["sobel_x"])) -
                  F.conv2d(torch.tensor(crop)[None, None], torch.tensor(KERNELS["sobel_x"], dtype=torch.float32)[None, None])[0, 0].numpy()).max()
    res["naive_vs_torch_conv2d_max_abs_diff"] = float(diff)
    fig.tight_layout(); fig.savefig(figs / "conv2d_kernels.png", dpi=110); plt.close(fig)

    # --- learned first-layer filters and feature maps of the trained classifier
    w_path = Path(cfg["paths"]["experiments"]) / "classification" / "resnet18.pt"
    if w_path.exists():
        from smartpark.vision.classifier import build_classifier

        m = build_classifier("resnet18", pretrained=False)
        m.load_state_dict(torch.load(w_path, map_location="cpu"))
        W1 = m.conv1.weight.detach()
        W1 = (W1 - W1.min()) / (W1.max() - W1.min())
        fig, axs = plt.subplots(4, 16, figsize=(14, 3.6))
        for i, a in enumerate(axs.flat):
            a.imshow(W1[i].permute(1, 2, 0).numpy()); a.axis("off")
        fig.suptitle("ResNet-18 conv1 learned 7x7 filters")
        fig.savefig(figs / "resnet18_conv1_filters.png", dpi=110); plt.close(fig)
        rgb = torch.tensor(img)[None].repeat(3, 1, 1)[None]
        fmap = m.relu(m.bn1(m.conv1(rgb))).detach()[0]
        fig, axs = plt.subplots(2, 8, figsize=(14, 3.4))
        for i, a in enumerate(axs.flat):
            a.imshow(fmap[i].numpy(), cmap="viridis"); a.axis("off")
        fig.suptitle("Feature maps after conv1 on a full lot frame")
        fig.savefig(figs / "resnet18_feature_maps.png", dpi=110); plt.close(fig)
        res["learned_filters"] = True

    # --- 3D convolution over time
    vol = torch.tensor(np.stack(frames))[None, None]           # (N=1, C=1, T, H, W)
    k3 = torch.zeros(3, 5, 5)
    k3[0], k3[2] = -1 / 25, 1 / 25                              # d/dt of a 5x5 spatial average
    y3 = F.conv3d(vol, k3[None, None]).abs()[0, 0].numpy()      # (T-2, H-4, W-4)
    res["conv3d_input_shape"] = list(vol.shape)
    res["conv3d_output_shape"] = list(y3.shape)
    res["occupied_counts_in_stack"] = meta.n_occupied.tolist()
    T = len(frames)
    fig, axs = plt.subplots(2, T, figsize=(2.6 * T, 3.6))
    for t in range(T):
        axs[0, t].imshow(frames[t], cmap="gray"); axs[0, t].set_title(str(meta.timestamp.iloc[t])[11:16], fontsize=8)
        axs[0, t].axis("off"); axs[1, t].axis("off")
        if 1 <= t <= T - 2:
            axs[1, t].imshow(y3[t - 1], cmap="magma"); axs[1, t].set_title("3D conv response", fontsize=8)
    fig.suptitle("3D convolution (temporal derivative kernel) highlights arrivals and departures")
    fig.tight_layout(); fig.savefig(figs / "conv3d_temporal.png", dpi=110); plt.close(fig)
    save_json(res, out / "results.json")
    return res
