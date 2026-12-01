"""Object detection and instance segmentation of parking spaces.

Every space is an object with class 1 = vacant or 2 = occupied, so a single
detector both localises spaces (no hand-drawn lot map needed) and classifies
them. Benchmarked architectures:

* Faster R-CNN (two-stage, R-CNN family) with MobileNetV3-FPN or ResNet-50-FPN
* RetinaNet (one-stage, focal loss) with ResNet-50-FPN
* Mask R-CNN (instance segmentation) with ResNet-50-FPN
* YOLOv8 via Ultralytics (one-stage, real-time) — optional dependency

Anchors are shrunk to 12-192 px because parking spaces are small objects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from smartpark.eval.metrics import box_iou, detection_report
from smartpark.utils import Timer, experiment_dir, get_device, get_logger, save_json, set_seed, use_agg_backend
from smartpark.vision.datasets import DetDataset, collate_det

log = get_logger(__name__)
NUM_CLASSES = 3  # background, vacant, occupied


def group_norm(c: int):
    from torch import nn

    g = next(k for k in (32, 16, 8, 4, 2, 1) if c % k == 0)
    return nn.GroupNorm(g, c)


def build_detector(arch: str, size=(640, 360), pretrained=True):
    from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights
    from torchvision.models.detection import FasterRCNN, MaskRCNN, RetinaNet
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.backbone_utils import mobilenet_backbone, resnet_fpn_backbone
    from torchvision.ops.feature_pyramid_network import LastLevelP6P7

    W, H = size
    common = dict(min_size=H, max_size=max(W, H))  # keep native resolution, no upscaling to 800px

    def wts(w):
        return w if pretrained else None

    # Frozen BatchNorm is right for ImageNet weights. From a random init it is an identity map
    # (RPN never learns), and trainable BatchNorm has unreliable running statistics at detection
    # batch sizes of 2-4, so we use GroupNorm (He et al., "Rethinking ImageNet Pre-training").
    from torchvision.ops.misc import FrozenBatchNorm2d
    norm = FrozenBatchNorm2d if pretrained else group_norm
    tl = 3 if pretrained else 5

    try:
        if arch == "fasterrcnn_mobilenet":
            bb = mobilenet_backbone(backbone_name="mobilenet_v3_large", weights=wts(MobileNet_V3_Large_Weights.DEFAULT),
                                    fpn=True, trainable_layers=6, norm_layer=norm)
            anchors = AnchorGenerator(((12, 24, 48, 96, 192),) * 3, ((0.5, 1.0, 2.0),) * 3)
            return FasterRCNN(bb, NUM_CLASSES, rpn_anchor_generator=anchors, **common)
        if arch in ("fasterrcnn_resnet50", "maskrcnn"):
            bb = resnet_fpn_backbone(backbone_name="resnet50", weights=wts(ResNet50_Weights.DEFAULT), trainable_layers=tl,
                                     norm_layer=norm)
            anchors = AnchorGenerator(((12,), (24,), (48,), (96,), (192,)), ((0.5, 1.0, 2.0),) * 5)
            cls = MaskRCNN if arch == "maskrcnn" else FasterRCNN
            return cls(bb, NUM_CLASSES, rpn_anchor_generator=anchors, **common)
        if arch == "retinanet":
            bb = resnet_fpn_backbone(backbone_name="resnet50", weights=wts(ResNet50_Weights.DEFAULT), trainable_layers=tl, norm_layer=norm,
                                     returned_layers=[2, 3, 4], extra_blocks=LastLevelP6P7(256, 256))
            sizes = tuple((s, int(s * 2 ** (1 / 3)), int(s * 2 ** (2 / 3))) for s in (12, 24, 48, 96, 192))
            anchors = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * 5)
            return RetinaNet(bb, NUM_CLASSES, anchor_generator=anchors, **common)
    except Exception as e:
        if pretrained:
            log.warning("pretrained backbone unavailable (%s); random init", e)
            return build_detector(arch, size, False)
        raise
    raise ValueError(arch)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, gts = [], []
    for imgs, tgts in loader:
        outs = model([i.to(device) for i in imgs])
        for o, t in zip(outs, tgts):
            preds.append({k: v.cpu().numpy() for k, v in o.items()})
            gts.append({k: v.numpy() for k, v in t.items()})
    return preds, gts


def mask_iou(preds, gts, thr=0.5) -> float:
    """Mean mask IoU over ground-truth instances matched by box IoU >= 0.5."""
    vals = []
    for p, g in zip(preds, gts):
        if len(p.get("masks", [])) == 0 or len(g["boxes"]) == 0:
            continue
        ious = box_iou(g["boxes"], p["boxes"])
        for i in range(len(g["boxes"])):
            j = ious[i].argmax()
            if ious[i, j] < 0.5:
                continue
            pm, gm = p["masks"][j, 0] >= thr, g["masks"][i].astype(bool)
            vals.append((pm & gm).sum() / max((pm | gm).sum(), 1))
    return float(np.mean(vals)) if vals else float("nan")


def train_one(arch, cfg, device, out: Path) -> dict:
    dc = cfg["detection"]
    proc = Path(cfg["paths"]["processed"])
    masks = arch == "maskrcnn"
    tr, va, te = (DetDataset(proc, s, s == "train", masks) for s in ("train", "val", "test"))
    model = build_detector(arch, tuple(cfg["data"]["seg"]["size"]), cfg["classifier"]["pretrained"]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=dc["lr"], momentum=0.9, weight_decay=1e-4)
    steps = dc["epochs"] * max(1, len(tr) // dc["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=dc["lr"], total_steps=max(steps, 1) + 1, pct_start=0.1)
    best, hist = -1.0, []
    with Timer() as t:
        for ep in range(dc["epochs"]):
            model.train()
            for imgs, tgts in DataLoader(tr, dc["batch_size"], shuffle=True, collate_fn=collate_det, drop_last=len(tr) > dc["batch_size"]):
                imgs = [i.to(device) for i in imgs]
                tgts = [{k: v.to(device) for k, v in tt.items()} for tt in tgts]
                loss = sum(model(imgs, tgts).values())
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step(); sched.step()
            p, g = predict(model, DataLoader(va, dc["batch_size"], collate_fn=collate_det), device)
            m = detection_report(p, g, score_thr=dc["score_threshold"])["mAP@0.5"]
            hist.append(m)
            log.info("[%s] epoch %d  loss %.3f  val mAP@0.5 %.4f", arch, ep + 1, loss.item(), m)
            if np.nan_to_num(m, nan=0) >= best:
                best = np.nan_to_num(m, nan=0); torch.save(model.state_dict(), out / f"{arch}.pt")
    model.load_state_dict(torch.load(out / f"{arch}.pt", map_location=device))
    p, g = predict(model, DataLoader(te, dc["batch_size"], collate_fn=collate_det), device)
    rep = detection_report(p, g, score_thr=dc["score_threshold"])
    if masks:
        rep["mask_mIoU_matched"] = mask_iou(p, g)
    rep.update(train_seconds=t.seconds, val_map_curve=hist, n_parameters=int(sum(q.numel() for q in model.parameters())))
    draw(te, p, out / "figures" / f"{arch}_detections.png", dc["score_threshold"])
    return rep


def draw(ds, preds, path, thr, n=2):
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(n, 1, figsize=(9, 3.2 * n))
    axs = np.atleast_1d(axs)
    for k in range(min(n, len(ds))):
        img, _ = ds[k]
        axs[k].imshow(img.permute(1, 2, 0).numpy())
        p = preds[k]
        for b, l, s in zip(p["boxes"], p["labels"], p["scores"]):
            if s < thr:
                continue
            c = "red" if l == 2 else "lime"
            axs[k].add_patch(mp.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1))
        axs[k].set_title(f"{int(((p['labels'] == 2) & (p['scores'] >= thr)).sum())} occupied / "
                         f"{int(((p['labels'] == 1) & (p['scores'] >= thr)).sum())} vacant detected", fontsize=9)
        axs[k].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run(cfg, include_instance=True) -> dict:
    use_agg_backend()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out = experiment_dir(cfg, "detection")
    results = {}
    inst = cfg["detection"].get("instance_arch")
    archs = list(cfg["detection"]["archs"]) + ([inst] if include_instance and inst else [])
    for arch in archs:
        set_seed(cfg["seed"])
        results[arch] = train_one(arch, cfg, device, out)
        log.info("%s test mAP@0.5 %.4f", arch, results[arch]["mAP@0.5"])
    save_json(results, out / "results.json")
    return results


def run_yolo(cfg) -> dict:
    """Train/evaluate YOLOv8 on the exported dataset (pip install ultralytics)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        log.warning("ultralytics not installed — `pip install ultralytics` to run the YOLO benchmark")
        return {"skipped": "ultralytics not installed"}
    yc = cfg["detection"]["yolo"]
    out = experiment_dir(cfg, "yolo")
    data = Path(cfg["paths"]["processed"]) / "yolo" / "data.yaml"
    model = YOLO(yc["model"])
    model.train(data=str(data), epochs=yc["epochs"], imgsz=yc["imgsz"], project=str(out), name="train",
                seed=cfg["seed"], exist_ok=True, verbose=False)
    m = model.val(data=str(data), split="test", project=str(out), name="test", exist_ok=True)
    res = {"mAP@0.5": float(m.box.map50), "mAP@0.5:0.95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr), "speed_ms": dict(m.speed)}
    save_json(res, out / "results.json")
    return res
