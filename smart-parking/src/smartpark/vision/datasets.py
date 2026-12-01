"""PyTorch datasets over the prepared PKLot artefacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def patch_transforms(size: int, train: bool, augment: bool = True):
    ops = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if train and augment:
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                T.ColorJitter(0.35, 0.35, 0.3, 0.03),          # sun / cloud / rain lighting
                T.RandomApply([T.GaussianBlur(3, (0.1, 1.2))], p=0.3),  # rain blur
                T.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.9, 1.1))]
    ops += [T.Resize((size, size), antialias=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


class PatchDataset(Dataset):
    """Rectified parking-space patches with occupancy labels and metadata."""

    def __init__(self, npz_path, size=64, train=False, augment=True, extra: tuple | None = None):
        d = np.load(npz_path)
        self.X, self.y = d["X"], d["y"].astype(np.int64)
        self.lot, self.weather = d["lot"], d["weather"]
        if extra is not None:  # (X_synth, y_synth, weather_synth) from the GAN
            Xs, ys, ws = extra
            self.X = np.concatenate([self.X, Xs])
            self.y = np.concatenate([self.y, ys])
            self.weather = np.concatenate([self.weather, ws])
            self.lot = np.concatenate([self.lot, np.full(len(ys), -1)])
        self.tf = patch_transforms(size, train, augment)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.X[i])), self.y[i]


class SegDataset(Dataset):
    """Full frames + 3-class masks (background / vacant / occupied)."""

    def __init__(self, root, split, train=False):
        self.dir = Path(root) / "seg" / split
        self.index = json.loads((self.dir / "index.json").read_text())
        self.train = train
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.jitter = T.ColorJitter(0.3, 0.3, 0.2)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e = self.index[i]
        img = T.functional.to_dtype(T.functional.to_image(Image.open(self.dir / "images" / f"{e['image_id']}.jpg").convert("RGB")), torch.float32, scale=True)
        mask = torch.from_numpy(np.array(Image.open(self.dir / "masks" / f"{e['image_id']}.png"))).long()
        if self.train:
            if torch.rand(1) < 0.5:
                img, mask = img.flip(-1), mask.flip(-1)
            img = self.jitter(img)
        return self.norm(img), mask


class DetDataset(Dataset):
    """torchvision detection targets: boxes, labels (1 vacant, 2 occupied) and instance masks."""

    def __init__(self, root, split, train=False, with_masks=False):
        self.dir = Path(root) / "seg" / split
        self.index = json.loads((self.dir / "index.json").read_text())
        self.train, self.with_masks = train, with_masks

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e = self.index[i]
        im = Image.open(self.dir / "images" / f"{e['image_id']}.jpg").convert("RGB")
        W, H = im.size
        img = T.functional.to_dtype(T.functional.to_image(im), torch.float32, scale=True)
        boxes, labels, masks = [], [], []
        for inst in e["instances"]:
            p = np.asarray(inst["poly"])
            x0, y0 = p.min(0).clip(0, None)
            x1, y1 = np.minimum(p.max(0), [W - 1, H - 1])
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            boxes.append([x0, y0, x1, y1])
            labels.append(inst["label"])
            if self.with_masks:
                m = Image.new("L", (W, H), 0)
                ImageDraw.Draw(m).polygon([tuple(q) for q in inst["poly"]], fill=1)
                masks.append(np.array(m))
        t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
             "labels": torch.tensor(labels, dtype=torch.int64)}
        if self.with_masks:
            t["masks"] = torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, H, W), dtype=torch.uint8)
        if self.train and torch.rand(1) < 0.5:
            img = img.flip(-1)
            b = t["boxes"].clone()
            t["boxes"][:, 0], t["boxes"][:, 2] = W - b[:, 2], W - b[:, 0]
            if self.with_masks:
                t["masks"] = t["masks"].flip(-1)
        return img, t


def collate_det(batch):
    return tuple(zip(*batch))
