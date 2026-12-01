"""Command-line interface.

    python -m smartpark.cli prepare                    # parse PKLot, split, build all datasets
    python -m smartpark.cli scratch|classify|segment|detect|yolo|convviz|forecast|vae|gan
    python -m smartpark.cli integrate                  # camera -> count -> forecast evaluation
    python -m smartpark.cli benchmark | dashboard
    python -m smartpark.cli analyze --image frame.jpg --lot PUCPR
    python -m smartpark.cli all                        # everything, in order

Common flags: -c CONFIG (default configs/default.yaml), -o key=value overrides.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smartpark.utils import get_logger, load_config, save_json

log = get_logger("smartpark")


def cmd_synth(cfg, a):
    from smartpark.data.synthetic import generate

    generate(Path(cfg["paths"]["raw"]).parent, days=a.days, seed=cfg["seed"])


def cmd_prepare(cfg, a):
    from smartpark.data import prepare as P
    from smartpark.data.pklot import dataset_audit, load_manifest, scan_official, write_manifest
    from smartpark.data.splits import assign_splits

    raw, out = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["processed"])
    if not a.skip_scan:
        write_manifest(scan_official(raw), out)
    df, ann = load_manifest(out)
    df = assign_splits(df, cfg)
    df.to_csv(out / "images.csv", index=False)
    audit = dataset_audit(df)
    audit["split_images"] = df.split.value_counts().to_dict()
    audit["split_days"] = df.groupby("split")["date"].nunique().to_dict()
    audit["patches"] = P.build_patches(df, ann, raw, out, cfg)
    audit["seg_frames"] = P.build_seg(df, ann, raw, out, cfg)
    P.build_yolo(df, ann, raw, out, cfg)
    if a.yolo_seg:
        P.build_yolo(df, ann, raw, out, cfg, polygons=True)
    P.build_timeseries(df, out)
    save_json(audit, Path(cfg["paths"]["experiments"]) / "dataset" / "results.json")
    log.info("dataset audit: %s", {k: audit[k] for k in ("images", "spaces_known", "occupied_fraction", "split_images")})


def _runner(module, fn="run"):
    def go(cfg, a):
        import importlib

        return getattr(importlib.import_module(module), fn)(cfg)
    return go


def cmd_analyze(cfg, a):
    from PIL import Image

    from smartpark.app.pipeline import ParkingAnalyzer

    an = ParkingAnalyzer(cfg, a.arch)
    res = an.analyze(Image.open(a.image), an.layout(a.lot))
    out = Path(a.out or "analysis_overlay.jpg")
    res["overlay"].save(out)
    print(f"{a.lot}: {res['n_free']} free / {res['n_spaces']} spaces "
          f"({res['occupancy_rate']:.0%} occupied) — overlay saved to {out}")


def cmd_dashboard(cfg, a):
    from smartpark.eval.dashboard import build

    print("dashboard:", build(cfg["paths"]["experiments"]))


PIPELINE = ["scratch", "classify", "segment", "detect", "convviz", "forecast", "vae", "gan", "integrate",
            "benchmark", "dashboard"]
COMMANDS = {
    "synth": cmd_synth, "prepare": cmd_prepare,
    "scratch": _runner("smartpark.scratch.experiments"),
    "classify": _runner("smartpark.vision.classifier"),
    "segment": _runner("smartpark.vision.segmentation"),
    "detect": _runner("smartpark.vision.detection"),
    "yolo": _runner("smartpark.vision.detection", "run_yolo"),
    "convviz": _runner("smartpark.vision.conv_viz"),
    "forecast": _runner("smartpark.temporal.forecast"),
    "vae": _runner("smartpark.generative.vae"),
    "gan": _runner("smartpark.generative.gan"),
    "integrate": _runner("smartpark.app.pipeline", "camera_to_forecast"),
    "benchmark": _runner("smartpark.eval.benchmark"),
    "analyze": cmd_analyze, "dashboard": cmd_dashboard,
}


def main(argv=None):
    p = argparse.ArgumentParser(prog="smartpark", description="Smart Parking Occupancy and Vehicle Flow Predictor")
    p.add_argument("command", choices=[*COMMANDS, "all"])
    p.add_argument("-c", "--config", default=None)
    p.add_argument("-o", "--override", action="append", default=[], help="dotted key=value, repeatable")
    p.add_argument("--days", type=int, default=6, help="synth: number of days per lot")
    p.add_argument("--skip-scan", action="store_true", help="prepare: reuse an existing manifest (Hugging Face source)")
    p.add_argument("--yolo-seg", action="store_true", help="prepare: also export YOLO polygon labels")
    p.add_argument("--image"); p.add_argument("--lot", default="PUCPR"); p.add_argument("--arch"); p.add_argument("--out")
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.override)
    from smartpark.utils import set_seed

    set_seed(cfg["seed"])
    steps = PIPELINE if a.command == "all" else [a.command]
    for s in steps:
        log.info("==== %s ====", s)
        COMMANDS[s](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
