"""Semantic segmentation of parking lots into background / vacant / occupied pixels.

Models: a U-Net written here (encoder-decoder with skip connections) and
torchvision's DeepLabV3-MobileNetV3 (atrous convolutions, ASPP).
Besides mIoU/Dice we convert the pixel map back into per-space decisions
(majority vote inside each space polygon) so segmentation can be compared
directly with the patch classifier.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from smartpark.eval.metrics import classification_report, segmentation_scores, update_confusion
from smartpark.utils import Timer, experiment_dir, get_device, get_logger, save_json, set_seed, use_agg_backend
from smartpark.vision.datasets import IMAGENET_MEAN, IMAGENET_STD, SegDataset

log = get_logger(__name__)


class DoubleConv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, n_classes=3, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.inc = DoubleConv(3, ch[0])
        self.downs = nn.ModuleList([DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            s = skips.pop()
            y = up(y)
            y = F.pad(y, [0, s.shape[-1] - y.shape[-1], 0, s.shape[-2] - y.shape[-2]])
            y = dec(torch.cat([s, y], 1))
        return self.out(y)


class TVSeg(nn.Module):
    """Wrap torchvision segmentation models so forward returns a tensor."""

    def __init__(self, arch, n_classes=3, pretrained=True):
        super().__init__()
        import torchvision.models.segmentation as S
        from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights

        try:
            if arch == "deeplabv3_mobilenet":
                self.m = S.deeplabv3_mobilenet_v3_large(weights=None, num_classes=n_classes, aux_loss=False,
                                                        weights_backbone=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
            elif arch == "fcn_resnet50":
                self.m = S.fcn_resnet50(weights=None, num_classes=n_classes, aux_loss=False,
                                        weights_backbone=ResNet50_Weights.DEFAULT if pretrained else None)
            else:
                raise ValueError(arch)
        except Exception as e:
            if not pretrained:
                raise
            log.warning("backbone weights unavailable (%s); random init", e)
            self.__init__(arch, n_classes, False)

    def forward(self, x):
        return self.m(x)["out"]


def build_seg_model(arch: str, pretrained=True) -> nn.Module:
    return UNet() if arch == "unet" else TVSeg(arch, pretrained=pretrained)


def dice_loss(logits, target, n_classes=3, eps=1.0):
    p = logits.softmax(1)
    oh = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((0, 2, 3)) + oh.sum((0, 2, 3)) + eps)).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    conf = np.zeros((3, 3), np.int64)
    preds = []
    for x, m in loader:
        p = model(x.to(device)).argmax(1).cpu()
        update_confusion(conf, p.numpy(), m.numpy())
        preds.extend(p.numpy())
    return segmentation_scores(conf), preds


def space_level(preds, index) -> dict:
    """Majority vote of predicted pixels inside each ground-truth space polygon."""
    y, s = [], []
    for pm, e in zip(preds, index):
        H, W = pm.shape
        for inst in e["instances"]:
            mk = Image.new("L", (W, H), 0)
            ImageDraw.Draw(mk).polygon([tuple(q) for q in inst["poly"]], fill=1)
            px = pm[np.array(mk, bool)]
            if px.size == 0:
                continue
            occ, vac = (px == 2).sum(), (px == 1).sum()
            y.append(int(inst["label"] == 2))
            s.append(occ / max(occ + vac, 1))
    return classification_report(np.array(y), np.array(s))


def overlay_figure(ds, preds, path, n=3):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([(0, 0, 0, 0), (0.1, 0.8, 0.2, 0.55), (0.9, 0.1, 0.1, 0.55)])
    fig, axs = plt.subplots(n, 2, figsize=(10, 2.6 * n))
    m, s = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
    for r in range(n):
        x, gt = ds[r]
        img = (x * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
        for c, (mask, t) in enumerate(((gt.numpy(), "ground truth"), (preds[r], "prediction"))):
            axs[r, c].imshow(img); axs[r, c].imshow(mask, cmap=cmap, vmin=0, vmax=2)
            axs[r, c].set_title(t + " (green=vacant, red=occupied)", fontsize=8); axs[r, c].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run(cfg) -> dict:
    use_agg_backend()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    sc = cfg["segmentation"]
    proc = Path(cfg["paths"]["processed"])
    out = experiment_dir(cfg, "segmentation")
    tr, va, te = SegDataset(proc, "train", True), SegDataset(proc, "val"), SegDataset(proc, "test")
    results = {}
    for arch in sc["archs"]:
        set_seed(cfg["seed"])
        model = build_seg_model(arch, cfg["classifier"]["pretrained"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=sc["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sc["epochs"])
        weights = torch.tensor([0.2, 1.0, 1.0], device=device)  # background dominates the pixels
        best, hist = -1, []
        with Timer() as t:
            for ep in range(sc["epochs"]):
                model.train()
                for x, m in DataLoader(tr, sc["batch_size"], shuffle=True):
                    x, m = x.to(device), m.to(device)
                    lg = model(x)
                    loss = F.cross_entropy(lg, m, weight=weights) + dice_loss(lg, m)
                    opt.zero_grad(); loss.backward(); opt.step()
                sched.step()
                sv, _ = evaluate(model, DataLoader(va, sc["batch_size"]), device)
                hist.append(sv["mIoU"])
                log.info("[%s] epoch %d val mIoU %.4f", arch, ep + 1, sv["mIoU"])
                if sv["mIoU"] > best:
                    best = sv["mIoU"]; torch.save(model.state_dict(), out / f"{arch}.pt")
        model.load_state_dict(torch.load(out / f"{arch}.pt", map_location=device))
        st, preds = evaluate(model, DataLoader(te, sc["batch_size"]), device)
        st["space_level_from_pixels"] = space_level(preds, te.index)
        st.update(train_seconds=t.seconds, val_mIoU_curve=hist,
                  n_parameters=int(sum(p.numel() for p in model.parameters())))
        results[arch] = st
        overlay_figure(te, preds, out / "figures" / f"{arch}_overlay.png")
        log.info("%s test mIoU %.4f mDice %.4f", arch, st["mIoU"], st["mDice"])
    save_json(results, out / "results.json")
    return results
