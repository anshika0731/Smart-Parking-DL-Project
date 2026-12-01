"""Builds experiments/dashboard.html: one page with every metric table and figure."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

SECTIONS = [
    ("dataset", "Dataset audit"),
    ("scratch", "Units I-III: from-scratch NumPy (neurons, MLP, optimisers, learning rules, RBM)"),
    ("classification", "Unit IV: classification (ResNet-18 / GoogLeNet / compact CNN)"),
    ("segmentation", "Unit IV: semantic segmentation"),
    ("detection", "Unit IV: detection & instance segmentation"),
    ("yolo", "Unit IV: YOLOv8"),
    ("conv_viz", "2D / 3D convolution visualisation"),
    ("forecast", "Unit V: sequence models (RNN / LSTM / Transformer)"),
    ("vae", "Unit V: variational autoencoder"),
    ("gan", "Unit V: conditional GAN"),
    ("integration", "Integrated product: camera -> count -> forecast"),
    ("benchmark", "Inference benchmark"),
]


def _flatten(d, prefix="", depth=0, out=None):
    out = [] if out is None else out
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and depth < 3:
            _flatten(v, key + " / ", depth + 1, out)
        elif isinstance(v, list) and len(v) > 8:
            continue  # curves are shown as figures
        else:
            if isinstance(v, float):
                v = f"{v:.4f}"
            out.append((key, v))
    return out


def build(exp_dir: str | Path) -> Path:
    exp = Path(exp_dir)
    parts = ["<!doctype html><meta charset=utf-8><title>SmartPark Results</title>",
             "<style>body{font:14px system-ui;margin:24px auto;max-width:1100px;padding:0 16px;color:#222}"
             "h1{font-size:22px}h2{font-size:17px;margin-top:36px;border-bottom:2px solid #ddd;padding-bottom:4px}"
             "table{border-collapse:collapse;font-size:12.5px;margin:8px 0}td{border:1px solid #e3e3e3;padding:3px 8px}"
             "td:first-child{color:#555}img{max-width:100%;margin:6px 0;border:1px solid #eee}"
             "details{margin:6px 0}@media(prefers-color-scheme:dark){body{background:#151515;color:#ddd}td{border-color:#333}}</style>",
             "<h1>SmartPark — Smart Parking Occupancy and Vehicle Flow Predictor (Project 52)</h1>"]
    for key, title in SECTIONS:
        d = exp / key
        res = d / "results.json"
        if not res.exists():
            continue
        parts.append(f"<h2>{html.escape(title)}</h2>")
        rows = _flatten(json.loads(res.read_text()))
        parts.append("<details open><summary>metrics</summary><table>" + "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))[:200]}</td></tr>" for k, v in rows) + "</table></details>")
        for img in sorted((d / "figures").glob("*.*")) if (d / "figures").exists() else []:
            if img.suffix.lower() in (".png", ".jpg"):
                b64 = base64.b64encode(img.read_bytes()).decode()
                mime = "png" if img.suffix == ".png" else "jpeg"
                parts.append(f"<p><b>{html.escape(img.stem)}</b><br><img src='data:image/{mime};base64,{b64}'></p>")
    path = exp / "dashboard.html"
    path.write_text("\n".join(parts))
    return path
