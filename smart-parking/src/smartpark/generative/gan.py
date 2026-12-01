"""Conditional DCGAN that synthesises patches for a given (occupancy, weather).

Purpose: rainy frames are only ~15% of PKLot, so the classifier is weakest
there. We generate extra rainy patches and test whether adding them improves
accuracy on *real* rainy test patches (augmentation utility). We also report
condition consistency: how often a trained classifier agrees with the
occupancy label the generator was asked for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from smartpark.data.pklot import WEATHERS
from smartpark.generative.common import grid, load_patches
from smartpark.utils import Timer, experiment_dir, get_device, get_logger, save_json, set_seed, use_agg_backend

log = get_logger(__name__)
N_COND = 2 * len(WEATHERS)  # occupancy x weather


def cond_index(occ, weather):
    return occ * len(WEATHERS) + weather


class Generator(nn.Module):
    def __init__(self, z=64, size=32):
        super().__init__()
        self.emb = nn.Embedding(N_COND, 32)
        s0 = size // 8
        self.fc = nn.Sequential(nn.Linear(z + 32, 256 * s0 * s0), nn.BatchNorm1d(256 * s0 * s0), nn.ReLU())
        self.s0 = s0
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh())

    def forward(self, z, c):
        h = self.fc(torch.cat([z, self.emb(c)], 1)).view(-1, 256, self.s0, self.s0)
        return self.net(h)


class Discriminator(nn.Module):
    """Projection discriminator (Miyato & Koyama, 2018)."""

    def __init__(self, size=32):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, 64, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(128, 256, 4, 2, 1)), nn.LeakyReLU(0.2), nn.Flatten())
        feat = 256 * (size // 8) ** 2
        self.out = sn(nn.Linear(feat, 1))
        self.emb = sn(nn.Embedding(N_COND, feat))

    def forward(self, x, c):
        h = self.net(x)
        return self.out(h).squeeze(1) + (self.emb(c) * h).sum(1)


def train_gan(X, c, gc, device):
    G, D = Generator(gc["latent_dim"], gc["image_size"]).to(device), Discriminator(gc["image_size"]).to(device)
    oG = torch.optim.Adam(G.parameters(), lr=gc["lr"], betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=gc["lr"], betas=(0.5, 0.999))
    Xn = X * 2 - 1
    hist = {"d_loss": [], "g_loss": [], "d_real": [], "d_fake": []}
    for ep in range(gc["epochs"]):
        perm = torch.randperm(len(Xn))
        acc = np.zeros(4)
        nb = 0
        for s in range(0, len(Xn) - 1, gc["batch_size"]):
            b = perm[s:s + gc["batch_size"]]
            if len(b) < 2:
                continue
            xr, cr = Xn[b].to(device), c[b].to(device)
            z = torch.randn(len(b), gc["latent_dim"], device=device)
            xf = G(z, cr)
            # hinge loss
            dr, df = D(xr, cr), D(xf.detach(), cr)
            ld = F.relu(1 - dr).mean() + F.relu(1 + df).mean()
            oD.zero_grad(); ld.backward(); oD.step()
            lg = -D(xf, cr).mean()
            oG.zero_grad(); lg.backward(); oG.step()
            acc += [ld.item(), lg.item(), dr.mean().item(), df.mean().item()]
            nb += 1
        for k, v in zip(hist, acc / max(nb, 1)):
            hist[k].append(float(v))
        log.info("[gan] epoch %d  D %.3f  G %.3f", ep + 1, *(acc[:2] / max(nb, 1)))
    return G, hist


@torch.no_grad()
def sample(G, occ, weather, n, gc, device, out_size):
    G.eval()
    c = torch.full((n,), int(cond_index(occ, weather)), device=device)
    x = (G(torch.randn(n, gc["latent_dim"], device=device), c) + 1) / 2
    if out_size != x.shape[-1]:
        x = F.interpolate(x, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return (x.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)


def run(cfg) -> dict:
    use_agg_backend()
    import matplotlib.pyplot as plt

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    gc = cfg["gan"]
    out = experiment_dir(cfg, "gan")
    X, y, w = load_patches(cfg, "train", gc["image_size"])
    c = cond_index(y, w)
    with Timer() as t:
        G, hist = train_gan(X, c, gc, device)
    torch.save(G.state_dict(), out / "generator.pt")
    R = {"history": hist, "train_seconds": t.seconds,
         "train_condition_counts": {f"{'occ' if k >= 3 else 'vac'}_{WEATHERS[k % 3]}": int((c == k).sum()) for k in range(N_COND)}}

    # sample grid per condition
    rows = [torch.tensor(sample(G, o, wi, 10, gc, device, gc["image_size"])).permute(0, 3, 1, 2).float() / 255
            for o in (0, 1) for wi in range(len(WEATHERS))]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.imshow(grid(torch.cat(rows), 10)); ax.axis("off")
    ax.set_title("cGAN samples. rows: vacant Sunny/Cloudy/Rainy, occupied Sunny/Cloudy/Rainy")
    fig.savefig(out / "figures" / "gan_samples.png", dpi=110); plt.close(fig)

    # condition consistency with a trained classifier
    from smartpark.vision.classifier import build_classifier
    from smartpark.vision.datasets import patch_transforms

    psize = cfg["data"]["patches"]["size"]
    clf_path = Path(cfg["paths"]["experiments"]) / "classification" / "small_cnn.pt"
    if clf_path.exists():
        clf = build_classifier("small_cnn", False)
        clf.load_state_dict(torch.load(clf_path, map_location="cpu"))
        clf.eval()
        tf = patch_transforms(psize, False)
        agree = []
        for o in (0, 1):
            imgs = sample(G, o, WEATHERS.index("Rainy"), 200, gc, device, psize)
            with torch.no_grad():
                pr = clf(torch.stack([tf(im) for im in imgs])).argmax(1).numpy()
            agree.append(float((pr == o).mean()))
        R["condition_consistency_rainy"] = {"vacant": agree[0], "occupied": agree[1]}

    # augmentation utility: does synthetic rainy data help on real rainy test patches?
    R["augmentation_utility"] = augmentation_utility(cfg, G, device)
    save_json(R, out / "results.json")
    return R


def augmentation_utility(cfg, G, device) -> dict:
    from torch.utils.data import DataLoader

    from smartpark.eval.metrics import classification_report
    from smartpark.vision.classifier import build_classifier, fit, predict
    from smartpark.vision.datasets import PatchDataset

    gc, cc = cfg["gan"], cfg["classifier"]
    proc = Path(cfg["paths"]["processed"])
    psize = cfg["data"]["patches"]["size"]
    rainy = WEATHERS.index("Rainy")
    n = gc["n_synthetic_rainy"] // 2
    Xs = np.concatenate([sample(G, 0, rainy, n, gc, device, psize), sample(G, 1, rainy, n, gc, device, psize)])
    ys = np.array([0] * n + [1] * n)
    te = PatchDataset(proc / "patches_test.npz", psize)
    m = te.weather == rainy
    if m.sum() < 10:
        return {"skipped": "too few rainy test patches"}
    te.X, te.y, te.weather, te.lot = te.X[m], te.y[m], te.weather[m], te.lot[m]
    va = PatchDataset(proc / "patches_val.npz", psize)
    out = Path(cfg["paths"]["experiments"]) / "gan"
    res = {}
    for name, extra in (("real_only", None), ("real_plus_gan_rainy", (Xs, ys, np.full(len(ys), rainy)))):
        set_seed(cfg["seed"])
        tr = PatchDataset(proc / "patches_train.npz", psize, train=True, extra=extra)
        model = build_classifier("small_cnn", False).to(device)
        fit(model, DataLoader(tr, cc["batch_size"], shuffle=True), DataLoader(va, cc["batch_size"]), cfg, device, out, f"util_{name}")
        p, y = predict(model, DataLoader(te, cc["batch_size"]), device)
        r = classification_report(y, p)
        res[name] = {"rainy_test_accuracy": r["accuracy"], "rainy_test_f1": r["f1"], "n_rainy_test": r["n"]}
    res["delta_accuracy"] = res["real_plus_gan_rainy"]["rainy_test_accuracy"] - res["real_only"]["rainy_test_accuracy"]
    log.info("GAN augmentation utility on real rainy patches: %+.4f accuracy", res["delta_accuracy"])
    return res
