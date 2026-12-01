from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_patches(cfg, split="train", size=32):
    d = np.load(Path(cfg["paths"]["processed"]) / f"patches_{split}.npz")
    x = torch.tensor(d["X"]).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return x, torch.tensor(d["y"]).long(), torch.tensor(d["weather"]).long()


def grid(imgs: torch.Tensor, nrow: int) -> np.ndarray:
    imgs = imgs.clamp(0, 1).cpu()
    n, c, h, w = imgs.shape
    ncol = int(np.ceil(n / nrow))
    out = torch.ones(c, ncol * (h + 2), nrow * (w + 2))
    for k in range(n):
        r, q = divmod(k, nrow)
        out[:, r * (h + 2):r * (h + 2) + h, q * (w + 2):q * (w + 2) + w] = imgs[k]
    return out.permute(1, 2, 0).numpy()
