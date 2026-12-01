"""Integrated product: camera frame -> per-space occupancy -> free-space count -> forecast.

``ParkingAnalyzer`` is what a deployment runs every 5 minutes:
  1. take the lot's space map (drawn once at installation; here taken from PKLot annotations),
  2. rectify each space and classify it with the best CNN,
  3. draw an overlay and report free spaces,
  4. feed the occupancy history into the LSTM to forecast the next hour.

``camera_to_forecast`` evaluates that whole chain on held-out test days,
using ONLY vision-derived occupancy as forecaster input.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from smartpark.data.pklot import LOTS, WEATHERS, load_manifest
from smartpark.data.prepare import crop_space
from smartpark.eval.metrics import regression_report
from smartpark.utils import experiment_dir, get_device, get_logger, save_json, use_agg_backend

log = get_logger(__name__)


class ParkingAnalyzer:
    def __init__(self, cfg, arch: str | None = None, forecaster: str = "lstm"):
        self.cfg = cfg
        self.device = get_device(cfg["device"])
        exp = Path(cfg["paths"]["experiments"])
        self.arch = arch or self._best_arch(exp)
        from smartpark.vision.classifier import build_classifier
        from smartpark.vision.datasets import patch_transforms

        self.model = build_classifier(self.arch, False)
        self.model.load_state_dict(torch.load(exp / "classification" / f"{self.arch}.pt", map_location="cpu"))
        self.model.eval().to(self.device)
        self.psize = cfg["data"]["patches"]["size"]
        self.tf = patch_transforms(self.psize, False)
        self.df, self.ann = load_manifest(cfg["paths"]["processed"])
        self.fc = None
        fp = exp / "forecast" / f"{forecaster}.pt"
        if fp.exists():
            from smartpark.temporal.forecast import build_forecaster

            tc = cfg["data"]["timeseries"]
            self.fc = build_forecaster(forecaster, 5 + len(WEATHERS) + len(LOTS), len(tc["horizons"]), cfg["forecast"])
            self.fc.load_state_dict(torch.load(fp, map_location="cpu"))
            self.fc.eval()

    @staticmethod
    def _best_arch(exp: Path) -> str:
        import json

        res = json.loads((exp / "classification" / "results.json").read_text())
        cands = {k: v["f1"] for k, v in res.items() if isinstance(v, dict) and "f1" in v and k != "cross_lot"}
        return max(cands, key=cands.get)

    def layout(self, lot: str) -> list[dict]:
        """Space polygons for a lot (in that lot's native pixel coordinates)."""
        row = self.df[self.df.lot == lot].iloc[0]
        return [{"id": s["id"], "poly": s["poly"]} for s in self.ann[int(row.image_id)]]

    @torch.no_grad()
    def analyze(self, image: Image.Image, spaces: list[dict], threshold: float = 0.5) -> dict:
        image = image.convert("RGB")
        batch = torch.stack([self.tf(crop_space(image, s["poly"], self.psize)) for s in spaces]).to(self.device)
        prob = torch.softmax(self.model(batch), 1)[:, 1].cpu().numpy()
        occ = prob >= threshold
        overlay = image.copy()
        d = ImageDraw.Draw(overlay, "RGBA")
        for s, o, p in zip(spaces, occ, prob):
            col = (230, 40, 40, 110) if o else (40, 210, 80, 110)
            d.polygon([tuple(q) for q in s["poly"]], fill=col, outline=col[:3] + (255,))
        return {"probabilities": prob, "occupied": occ, "n_spaces": len(spaces), "n_occupied": int(occ.sum()),
                "n_free": int((~occ).sum()), "occupancy_rate": float(occ.mean()), "overlay": overlay}

    @torch.no_grad()
    def forecast(self, history: pd.DataFrame, lot: str) -> dict | None:
        """history: columns timestamp, occupancy_rate, weather (5-minute steps, most recent last)."""
        if self.fc is None:
            return None
        from smartpark.temporal.forecast import featurize

        tc = self.cfg["data"]["timeseries"]
        h = history.tail(tc["window"]).copy()
        if len(h) < tc["window"]:
            return None
        h["lot"] = lot
        x = torch.tensor(featurize(h.reset_index(drop=True)))[None]
        y = self.fc(x)[0].clamp(0, 1).numpy()
        return {f"+{k * tc['freq_min']}min": float(v) for k, v in zip(tc["horizons"], y)}


def camera_to_forecast(cfg, max_days: int = 3) -> dict:
    """End-to-end evaluation on test lot-days: vision counts vs truth, and forecasts driven by vision."""
    use_agg_backend()
    import matplotlib.pyplot as plt

    out = experiment_dir(cfg, "integration")
    an = ParkingAnalyzer(cfg)
    raw = Path(cfg["paths"]["raw"])
    tc = cfg["data"]["timeseries"]
    test = an.df[an.df.split == "test"].sort_values("timestamp")
    days = test.groupby(["lot", "date"]).size().sort_values(ascending=False).index[:max_days]
    count_err, fc_true, fc_pred, fc_gtin = [], [], [], []
    per_day = []
    for lot, date in days:
        g = test[(test.lot == lot) & (test.date == date)]
        rows = []
        for r in g.itertuples():
            spaces = [s for s in an.ann[r.image_id] if s["occ"] >= 0]
            with Image.open(raw / r.path) as im:
                res = an.analyze(im, spaces)
            rows.append({"timestamp": r.timestamp, "weather": r.weather, "pred_rate": res["occupancy_rate"],
                         "true_rate": r.occupancy_rate, "pred_occ": res["n_occupied"], "true_occ": r.n_occupied})
        s = pd.DataFrame(rows)
        count_err += list((s.pred_occ - s.true_occ).abs())
        per_day.append({"lot": lot, "date": date, "frames": len(s),
                        "count_MAE": float((s.pred_occ - s.true_occ).abs().mean())})
        if an.fc is not None:
            j = len(tc["horizons"]) - 1
            hz = tc["horizons"][j]
            for t in range(tc["window"], len(s) - hz):
                hist_v = s.iloc[t - tc["window"]:t].rename(columns={"pred_rate": "occupancy_rate"})
                hist_g = s.iloc[t - tc["window"]:t].rename(columns={"true_rate": "occupancy_rate"})
                pv, pg = an.forecast(hist_v, lot), an.forecast(hist_g, lot)
                if pv is None:
                    continue
                key = list(pv)[j]
                fc_pred.append(pv[key]); fc_gtin.append(pg[key]); fc_true.append(s.true_rate.iloc[t - 1 + hz])
        if len(per_day) == 1:
            fig, ax = plt.subplots(figsize=(10, 3.6))
            ax.plot(s.timestamp, s.true_rate, "k-", lw=2, label="ground truth")
            ax.plot(s.timestamp, s.pred_rate, "r--", label=f"camera ({an.arch})")
            ax.set(title=f"{lot} {date}: occupancy from the camera vs truth", ylabel="occupancy rate")
            ax.legend(); ax.grid(alpha=.3); fig.autofmt_xdate()
            fig.savefig(out / "figures" / "camera_vs_truth.png", dpi=110); plt.close(fig)
            sample_frame = res["overlay"]
            sample_frame.save(out / "figures" / "overlay_example.jpg")
    R = {"classifier": an.arch, "per_day": per_day, "count_MAE_spaces": float(np.mean(count_err)) if count_err else None}
    if fc_true:
        R["forecast_60min_from_camera"] = regression_report(fc_true, fc_pred)
        R["forecast_60min_from_ground_truth"] = regression_report(fc_true, fc_gtin)
    save_json(R, out / "results.json")
    log.info("integration: count MAE %.3f spaces/frame", R["count_MAE_spaces"] or float("nan"))
    return R
