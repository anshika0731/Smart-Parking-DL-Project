"""Metrics for every task, implemented without external evaluation toolkits."""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------ classification
def classification_report(y_true, y_prob, threshold=0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, float)
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    spec = tn / max(tn + fp, 1)
    # macro-F1 over both classes
    prec0, rec0 = tn / max(tn + fn, 1), spec
    f1_0 = 2 * prec0 * rec0 / max(prec0 + rec0, 1e-12)
    return {"accuracy": (tp + tn) / max(len(y_true), 1), "precision": prec, "recall": rec, "f1": f1,
            "specificity": spec, "macro_f1": (f1 + f1_0) / 2, "auroc": roc_auc(y_true, y_prob),
            "ece": expected_calibration_error(y_true, y_prob),
            "confusion_matrix": [[tn, fp], [fn, tp]], "n": int(len(y_true))}


def roc_auc(y_true, scores) -> float:
    """AUROC via the Mann-Whitney U statistic (tie-aware ranks)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, float)
    pos, neg = (y_true == 1).sum(), (y_true == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty(len(scores))
    s_sorted = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y_true == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def expected_calibration_error(y_true, prob, bins=10) -> float:
    y_true, prob = np.asarray(y_true), np.asarray(prob, float)
    conf = np.where(prob >= 0.5, prob, 1 - prob)
    correct = ((prob >= 0.5).astype(int) == y_true)
    ece, edges = 0.0, np.linspace(0.5, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


# -------------------------------------------------------------- segmentation
def segmentation_scores(conf_mat: np.ndarray, class_names=("background", "vacant", "occupied")) -> dict:
    """conf_mat[i, j] = pixels with true class i predicted as j."""
    tp = np.diag(conf_mat).astype(float)
    fp = conf_mat.sum(0) - tp
    fn = conf_mat.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"pixel_accuracy": float(tp.sum() / max(conf_mat.sum(), 1)),
            "mIoU": float(iou.mean()), "mDice": float(dice.mean()),
            "IoU": dict(zip(class_names, iou.round(4).tolist())),
            "Dice": dict(zip(class_names, dice.round(4).tolist()))}


def update_confusion(conf, pred, target, n_classes=3):
    idx = target.reshape(-1) * n_classes + pred.reshape(-1)
    conf += np.bincount(idx, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    return conf


# ----------------------------------------------------------------- detection
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def average_precision(preds: list[dict], gts: list[dict], cls: int, iou_thr=0.5) -> float:
    """All-point interpolated AP (VOC2010+/COCO style) for one class.

    preds: [{"boxes": (N,4), "scores": (N,), "labels": (N,)}], gts: [{"boxes", "labels"}]
    """
    dets, n_gt = [], 0
    matched = []
    for i, (p, g) in enumerate(zip(preds, gts)):
        gb = np.asarray(g["boxes"])[np.asarray(g["labels"]) == cls]
        n_gt += len(gb)
        matched.append(np.zeros(len(gb), bool))
        m = np.asarray(p["labels"]) == cls
        for b, s in zip(np.asarray(p["boxes"])[m], np.asarray(p["scores"])[m]):
            dets.append((s, i, b))
    if n_gt == 0:
        return float("nan")
    dets.sort(key=lambda d: -d[0])
    tp = np.zeros(len(dets))
    for k, (_, i, b) in enumerate(dets):
        gb = np.asarray(gts[i]["boxes"])[np.asarray(gts[i]["labels"]) == cls]
        if len(gb) == 0:
            continue
        ious = box_iou(b[None], gb)[0]
        j = ious.argmax()
        if ious[j] >= iou_thr and not matched[i][j]:
            tp[k], matched[i][j] = 1, True
    ctp = np.cumsum(tp)
    rec = ctp / n_gt
    prec = ctp / np.arange(1, len(dets) + 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_report(preds, gts, classes={1: "vacant", 2: "occupied"}, score_thr=0.5) -> dict:
    ap50 = {n: average_precision(preds, gts, c, 0.5) for c, n in classes.items()}
    ap_coco = {n: float(np.nanmean([average_precision(preds, gts, c, t) for t in np.arange(0.5, 0.96, 0.05)]))
               for c, n in classes.items()}
    # counting error (what a parking operator actually cares about)
    cnt_err = []
    for p, g in zip(preds, gts):
        keep = np.asarray(p["scores"]) >= score_thr
        pred_occ = int((np.asarray(p["labels"])[keep] == 2).sum())
        cnt_err.append(abs(pred_occ - int((np.asarray(g["labels"]) == 2).sum())))
    return {"mAP@0.5": float(np.nanmean(list(ap50.values()))), "mAP@0.5:0.95": float(np.nanmean(list(ap_coco.values()))),
            "AP@0.5": ap50, "occupied_count_MAE": float(np.mean(cnt_err)) if cnt_err else float("nan")}


# ---------------------------------------------------------------- regression
def regression_report(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "peak_error": float(np.abs(err).max()) if len(err) else float("nan"),
            "bias": float(err.mean())}
