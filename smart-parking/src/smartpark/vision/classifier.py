"""Parking-space occupancy classification: ResNet-18 vs GoogLeNet vs a compact CNN.

Reports in-distribution test metrics broken down by weather and lot, a
cross-lot generalisation test (train without one lot, test on it), error
galleries and Grad-CAM explanations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from smartpark.data.pklot import LOTS, WEATHERS
from smartpark.eval.metrics import classification_report
from smartpark.utils import Timer, experiment_dir, get_device, get_logger, save_json, set_seed, use_agg_backend
from smartpark.vision.datasets import IMAGENET_MEAN, IMAGENET_STD, PatchDataset

log = get_logger(__name__)


class SmallCNN(nn.Module):
    """Compact edge-friendly CNN (~mAlexNet scale) for smart-camera deployment."""

    def __init__(self, n_classes=2):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def _weights(fn_name: str, pretrained: bool):
    if not pretrained:
        return None
    import torchvision.models as tvm

    return {"resnet18": tvm.ResNet18_Weights.DEFAULT, "googlenet": tvm.GoogLeNet_Weights.DEFAULT,
            "mobilenet_v3_small": tvm.MobileNet_V3_Small_Weights.DEFAULT}[fn_name]


def build_classifier(arch: str, pretrained: bool = True, n_classes: int = 2) -> nn.Module:
    import torchvision.models as tvm

    try:
        w = _weights(arch, pretrained) if arch != "small_cnn" else None
        if arch == "small_cnn":
            return SmallCNN(n_classes)
        if arch == "resnet18":
            m = tvm.resnet18(weights=w)
            m.fc = nn.Linear(m.fc.in_features, n_classes)
        elif arch == "googlenet":
            m = tvm.googlenet(weights=w, aux_logits=w is not None, init_weights=w is None)
            m.aux_logits, m.aux1, m.aux2 = False, None, None
            m.fc = nn.Linear(m.fc.in_features, n_classes)
        elif arch == "mobilenet_v3_small":
            m = tvm.mobilenet_v3_small(weights=w)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
        else:
            raise ValueError(arch)
        return m
    except Exception as e:  # offline: no pretrained download possible
        if pretrained:
            log.warning("pretrained weights unavailable for %s (%s) — training from scratch", arch, e)
            return build_classifier(arch, False, n_classes)
        raise


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(F.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def fit(model, train_dl, val_dl, cfg, device, out: Path, tag: str) -> dict:
    cc = cfg["classifier"]
    opt = torch.optim.AdamW(model.parameters(), lr=cc["lr"], weight_decay=cc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cc["lr"], total_steps=cc["epochs"] * len(train_dl))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    hist, best = {"train_loss": [], "val_f1": [], "val_acc": []}, -1.0
    model.to(device)
    for ep in range(cc["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        p, yv = predict(model, val_dl, device)
        rep = classification_report(yv, p)
        hist["train_loss"].append(tot / n); hist["val_f1"].append(rep["f1"]); hist["val_acc"].append(rep["accuracy"])
        log.info("[%s] epoch %d  loss %.4f  val acc %.4f  val F1 %.4f", tag, ep + 1, tot / n, rep["accuracy"], rep["f1"])
        if rep["f1"] > best:
            best = rep["f1"]
            torch.save(model.state_dict(), out / f"{tag}.pt")
    model.load_state_dict(torch.load(out / f"{tag}.pt", map_location=device))
    return hist


def breakdown(ds: PatchDataset, p: np.ndarray, y: np.ndarray) -> dict:
    res = {}
    for name, arr, names in (("weather", ds.weather, WEATHERS), ("lot", ds.lot, LOTS)):
        res[name] = {}
        for i, nm in enumerate(names):
            m = arr == i
            if m.sum() > 10:
                r = classification_report(y[m], p[m])
                res[name][nm] = {"accuracy": r["accuracy"], "f1": r["f1"], "n": int(m.sum())}
    return res


def gradcam(model, layer, x, cls=1):
    """Grad-CAM heat-map for target class on a batch of inputs."""
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval()
    out = model(x)
    model.zero_grad()
    out[:, cls].sum().backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / (cam.amax((2, 3), keepdim=True) + 1e-8)
    return cam[:, 0].detach().cpu().numpy()


def _denorm(x):
    m, s = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def figures(model, arch, test_ds, p, y, out_fig: Path, device):
    import matplotlib.pyplot as plt

    wrong = np.where((p >= 0.5) != y)[0][:16]
    if len(wrong):
        fig, axs = plt.subplots(2, 8, figsize=(14, 4))
        for a in axs.flat:
            a.axis("off")
        for a, i in zip(axs.flat, wrong):
            a.imshow(_denorm(test_ds[i][0]))
            a.set_title(f"y={y[i]} p={p[i]:.2f}\n{WEATHERS[test_ds.weather[i]]}", fontsize=7)
        fig.suptitle(f"{arch}: misclassified test patches (error analysis)")
        fig.savefig(out_fig / f"{arch}_errors.png", dpi=110); plt.close(fig)
    layer = {"resnet18": lambda m: m.layer4, "googlenet": lambda m: m.inception5b,
             "small_cnn": lambda m: m.features[-1], "mobilenet_v3_small": lambda m: m.features[-1]}[arch](model)
    idx = np.random.default_rng(0).choice(len(test_ds), 8, replace=False)
    x = torch.stack([test_ds[i][0] for i in idx]).to(device)
    cams = gradcam(model, layer, x)
    fig, axs = plt.subplots(2, 8, figsize=(14, 4))
    for k in range(8):
        img = _denorm(x[k])
        axs[0, k].imshow(img); axs[0, k].set_title(f"y={y[idx[k]]}", fontsize=8)
        axs[1, k].imshow(img); axs[1, k].imshow(cams[k], cmap="jet", alpha=0.45)
        axs[0, k].axis("off"); axs[1, k].axis("off")
    fig.suptitle(f"{arch}: Grad-CAM for the 'occupied' class")
    fig.savefig(out_fig / f"{arch}_gradcam.png", dpi=110); plt.close(fig)


def run(cfg, extra_train=None, tag_suffix="") -> dict:
    use_agg_backend()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    cc = cfg["classifier"]
    proc = Path(cfg["paths"]["processed"])
    out = experiment_dir(cfg, "classification" + tag_suffix)
    size = cfg["data"]["patches"]["size"]
    train_ds = PatchDataset(proc / "patches_train.npz", size, train=True, augment=cc["augment"], extra=extra_train)
    val_ds = PatchDataset(proc / "patches_val.npz", size)
    test_ds = PatchDataset(proc / "patches_test.npz", size)
    nw = 2 if device.type == "cuda" else 0
    dl = lambda ds, sh: DataLoader(ds, cc["batch_size"], shuffle=sh, num_workers=nw)  # noqa: E731
    results = {}
    for arch in cc["archs"]:
        set_seed(cfg["seed"])
        model = build_classifier(arch, cc["pretrained"]).to(device)
        with Timer() as t:
            hist = fit(model, dl(train_ds, True), dl(val_ds, False), cfg, device, out, arch)
        p, y = predict(model, dl(test_ds, False), device)
        rep = classification_report(y, p)
        rep["by"] = breakdown(test_ds, p, y)
        rep["train_seconds"] = t.seconds
        rep["n_parameters"] = int(sum(q.numel() for q in model.parameters()))
        rep["history"] = hist
        results[arch] = rep
        figures(model, arch, test_ds, p, y, out / "figures", device)
        log.info("%s test: acc %.4f  F1 %.4f  AUROC %.4f", arch, rep["accuracy"], rep["f1"], rep["auroc"])
    if not tag_suffix:
        results["cross_lot"] = cross_lot(cfg, cc["archs"][0], device)
    save_json(results, out / "results.json")
    return results


def cross_lot(cfg, arch, device) -> dict:
    """Generalisation to an unseen parking lot: train on the other lots only."""
    proc = Path(cfg["paths"]["processed"])
    held = cfg["data"]["split"]["cross_lot_test"]
    hid = LOTS.index(held)
    size = cfg["data"]["patches"]["size"]
    cc = cfg["classifier"]
    tr = PatchDataset(proc / "patches_train.npz", size, train=True, augment=cc["augment"])
    keep = tr.lot != hid
    tr.X, tr.y, tr.lot, tr.weather = tr.X[keep], tr.y[keep], tr.lot[keep], tr.weather[keep]
    va = PatchDataset(proc / "patches_val.npz", size)
    keepv = va.lot != hid
    va.X, va.y, va.lot, va.weather = va.X[keepv], va.y[keepv], va.lot[keepv], va.weather[keepv]
    te = PatchDataset(proc / "patches_test.npz", size)
    m = te.lot == hid
    te.X, te.y, te.lot, te.weather = te.X[m], te.y[m], te.lot[m], te.weather[m]
    if len(te) == 0 or len(tr) == 0:
        return {"skipped": "no patches for held-out lot"}
    out = Path(cfg["paths"]["experiments"]) / "classification"
    model = build_classifier(arch, cc["pretrained"]).to(device)
    fit(model, DataLoader(tr, cc["batch_size"], shuffle=True), DataLoader(va, cc["batch_size"]), cfg, device, out,
        f"{arch}_crosslot_no_{held}")
    p, y = predict(model, DataLoader(te, cc["batch_size"]), device)
    rep = classification_report(y, p)
    log.info("cross-lot (%s unseen) acc %.4f F1 %.4f", held, rep["accuracy"], rep["f1"])
    return {"arch": arch, "held_out_lot": held, **{k: rep[k] for k in ("accuracy", "f1", "auroc", "n")}}
