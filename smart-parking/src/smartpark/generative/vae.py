"""Convolutional Variational Autoencoder for parking patches.

Learns a continuous latent space z ~ N(mu, sigma) with the
reparameterisation trick and ELBO = reconstruction + beta * KL.
Visualisations: latent space (coloured by occupancy and weather), linear
interpolation from an empty to an occupied space, samples from the prior,
and a linear probe showing how much occupancy information z carries.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from smartpark.data.pklot import WEATHERS
from smartpark.generative.common import grid, load_patches
from smartpark.utils import Timer, experiment_dir, get_device, get_logger, save_json, set_seed, use_agg_backend

log = get_logger(__name__)


class ConvVAE(nn.Module):
    def __init__(self, latent=16, size=32):
        super().__init__()
        self.size = size
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Flatten())
        feat = 128 * (size // 8) ** 2
        self.mu, self.logvar = nn.Linear(feat, latent), nn.Linear(feat, latent)
        self.fc = nn.Linear(latent, feat)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 128, self.size // 8, self.size // 8))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()   # reparameterisation trick
        return self.decode(z), mu, logvar


def elbo(xr, x, mu, logvar, beta=1.0):
    rec = F.binary_cross_entropy(xr, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(x)
    return rec + beta * kl, rec, kl


def svd_2d(Z: np.ndarray) -> np.ndarray:
    Zc = Z - Z.mean(0)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    return Zc @ Vt[:2].T


def run(cfg) -> dict:
    use_agg_backend()
    import matplotlib.pyplot as plt

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    vc = cfg["vae"]
    out = experiment_dir(cfg, "vae")
    X, y, w = load_patches(cfg, "train", vc["image_size"])
    Xt, yt, wt = load_patches(cfg, "test", vc["image_size"])
    model = ConvVAE(vc["latent_dim"], vc["image_size"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=vc["lr"])
    hist = {"elbo": [], "recon": [], "kl": []}
    with Timer() as t:
        for ep in range(vc["epochs"]):
            model.train()
            beta = min(1.0, (ep + 1) / max(1, vc["epochs"] // 3))   # KL warm-up avoids posterior collapse
            perm = torch.randperm(len(X))
            tots = np.zeros(3)
            for s in range(0, len(X), vc["batch_size"]):
                xb = X[perm[s:s + vc["batch_size"]]].to(device)
                xr, mu, lv = model(xb)
                loss, rec, kl = elbo(xr, xb, mu, lv, beta)
                opt.zero_grad(); loss.backward(); opt.step()
                tots += np.array([loss.item(), rec.item(), kl.item()]) * len(xb)
            for k, v in zip(hist, tots / len(X)):
                hist[k].append(float(v))
            log.info("[vae] epoch %d  -ELBO %.2f  recon %.2f  KL %.2f", ep + 1, *(tots / len(X)))
    torch.save(model.state_dict(), out / "vae.pt")

    model.eval()
    with torch.no_grad():
        mu_t, lv_t = [], []
        for s in range(0, len(Xt), 512):
            m, l = model.encode(Xt[s:s + 512].to(device))
            mu_t.append(m.cpu()); lv_t.append(l.cpu())
        mu_t = torch.cat(mu_t).numpy()
        xr, _, _ = model(Xt[:16].to(device))
        test_loss, test_rec, test_kl = elbo(model.decode(torch.tensor(mu_t[:512]).to(device)), Xt[:512].to(device),
                                            torch.tensor(mu_t[:512]).to(device), torch.cat(lv_t)[:512].to(device))
    # linear probe: is occupancy linearly decodable from the latent mean?
    from sklearn.linear_model import LogisticRegression

    mu_tr = []
    with torch.no_grad():
        for s in range(0, min(len(X), 5000), 512):
            mu_tr.append(model.encode(X[s:s + 512].to(device))[0].cpu())
    mu_tr = torch.cat(mu_tr).numpy()
    probe = LogisticRegression(max_iter=1000).fit(mu_tr, y[:len(mu_tr)].numpy())
    R = {"history": hist, "train_seconds": t.seconds, "test_neg_elbo": float(test_loss), "test_recon": float(test_rec),
         "test_kl": float(test_kl), "active_latent_dims": int((np.var(mu_t, 0) > 0.01).sum()),
         "linear_probe_occupancy_acc": float(probe.score(mu_t, yt.numpy()))}

    P = svd_2d(mu_t)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(P[:, 0], P[:, 1], c=yt, cmap="coolwarm", s=4, alpha=.6); ax[0].set_title("VAE latent (2-D projection): red=occupied")
    for i, wn in enumerate(WEATHERS):
        m = wt.numpy() == i
        ax[1].scatter(P[m, 0], P[m, 1], s=4, alpha=.5, label=wn)
    ax[1].legend(); ax[1].set_title("coloured by weather")
    fig.savefig(out / "figures" / "vae_latent_space.png", dpi=110); plt.close(fig)

    with torch.no_grad():
        i0 = int(np.where(yt.numpy() == 0)[0][0]); i1 = int(np.where(yt.numpy() == 1)[0][0])
        z0, z1 = torch.tensor(mu_t[i0]), torch.tensor(mu_t[i1])
        zs = torch.stack([z0 + a * (z1 - z0) for a in torch.linspace(0, 1, 10)]).to(device)
        interp = model.decode(zs)
        samples = model.decode(torch.randn(32, vc["latent_dim"], device=device))
    fig, axs = plt.subplots(3, 1, figsize=(10, 6.5))
    axs[0].imshow(grid(torch.cat([Xt[:16], xr.cpu()]), 16)); axs[0].set_title("top: input, bottom: reconstruction")
    axs[1].imshow(grid(interp, 10)); axs[1].set_title("latent interpolation: vacant -> occupied")
    axs[2].imshow(grid(samples, 16)); axs[2].set_title("samples from the prior N(0, I)")
    for a in axs:
        a.axis("off")
    fig.tight_layout(); fig.savefig(out / "figures" / "vae_samples.png", dpi=110); plt.close(fig)
    save_json(R, out / "results.json")
    log.info("VAE: test -ELBO %.2f, occupancy probe acc %.3f", R["test_neg_elbo"], R["linear_probe_occupancy_acc"])
    return R
