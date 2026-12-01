"""Inference benchmark: latency (mean/p50/p95), throughput, parameters, model size, memory."""
from __future__ import annotations

import os
import sys
import time
import ctypes

try:
    import resource
except ImportError:
    resource = None

from pathlib import Path

import numpy as np
import torch

from smartpark.utils import experiment_dir, get_device, get_logger, save_json

log = get_logger(__name__)


def _peak_rss_mb() -> float:
    if resource is not None:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024 if sys.platform == "darwin" else 1024)

    if sys.platform == "win32":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)

        process = ctypes.windll.kernel32.GetCurrentProcess()
        success = ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        )

        if success:
            return counters.PeakWorkingSetSize / (1024 * 1024)

    return 0.0

@torch.no_grad()
def time_model(fn, warmup=5, runs=50, device=None) -> dict:
    for _ in range(warmup):
        fn()
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    r = {"latency_ms_mean": float(ts.mean()), "latency_ms_p50": float(np.percentile(ts, 50)),
         "latency_ms_p95": float(np.percentile(ts, 95)), "throughput_per_s": float(1000 / ts.mean())}
    if device is not None and device.type == "cuda":
        r["gpu_peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return r


def describe(model, weight_path: Path | None) -> dict:
    return {"n_parameters": int(sum(p.numel() for p in model.parameters())),
            "weights_mb": round(weight_path.stat().st_size / 2 ** 20, 2) if weight_path and weight_path.exists() else None}


def run(cfg) -> dict:
    device = get_device(cfg["device"])
    bc = cfg["benchmark"]
    exp = Path(cfg["paths"]["experiments"])
    out = experiment_dir(cfg, "benchmark")
    R = {"device": str(device), "torch": torch.__version__}
    psize = cfg["data"]["patches"]["size"]
    W, H = cfg["data"]["seg"]["size"]
    n_spaces = 100  # PUCPR, the largest lot = one camera frame worth of patches

    from smartpark.vision.classifier import build_classifier
    for arch in cfg["classifier"]["archs"]:
        wp = exp / "classification" / f"{arch}.pt"
        if not wp.exists():
            continue
        m = build_classifier(arch, False); m.load_state_dict(torch.load(wp, map_location="cpu")); m.eval().to(device)
        x1 = torch.randn(1, 3, psize, psize, device=device)
        xf = torch.randn(n_spaces, 3, psize, psize, device=device)
        R[f"cls_{arch}"] = {**describe(m, wp), "single_patch": time_model(lambda: m(x1), bc["warmup"], bc["runs"], device),
                            "full_frame_100_spaces": time_model(lambda: m(xf), bc["warmup"], bc["runs"], device)}

    from smartpark.vision.segmentation import build_seg_model
    for arch in cfg["segmentation"]["archs"]:
        wp = exp / "segmentation" / f"{arch}.pt"
        if not wp.exists():
            continue
        m = build_seg_model(arch, False); m.load_state_dict(torch.load(wp, map_location="cpu")); m.eval().to(device)
        x = torch.randn(1, 3, H, W, device=device)
        R[f"seg_{arch}"] = {**describe(m, wp), "frame": time_model(lambda: m(x), bc["warmup"], bc["runs"], device)}

    from smartpark.vision.detection import build_detector
    for arch in [a for a in list(cfg["detection"]["archs"]) + [cfg["detection"].get("instance_arch")] if a]:
        wp = exp / "detection" / f"{arch}.pt"
        if not wp.exists():
            continue
        m = build_detector(arch, (W, H), False); m.load_state_dict(torch.load(wp, map_location="cpu")); m.eval().to(device)
        x = [torch.rand(3, H, W, device=device)]
        R[f"det_{arch}"] = {**describe(m, wp), "frame": time_model(lambda: m(x), max(1, bc["warmup"] // 2),
                                                                     max(3, bc["runs"] // 5), device)}

    from smartpark.temporal.forecast import build_forecaster
    tc = cfg["data"]["timeseries"]
    for arch in cfg["forecast"]["archs"]:
        wp = exp / "forecast" / f"{arch}.pt"
        if not wp.exists():
            continue
        m = build_forecaster(arch, 11, len(tc["horizons"]), cfg["forecast"])
        m.load_state_dict(torch.load(wp, map_location="cpu")); m.eval().to(device)
        x = torch.randn(1, tc["window"], 11, device=device)
        R[f"fc_{arch}"] = {**describe(m, wp), "window": time_model(lambda: m(x), bc["warmup"], bc["runs"], device)}

    R["process_peak_rss_mb"] = round(_peak_rss_mb(), 1)
    save_json(R, out / "results.json")
    for k, v in R.items():
        if isinstance(v, dict):
            lat = next((x["latency_ms_mean"] for x in v.values() if isinstance(x, dict) and "latency_ms_mean" in x), None)
            log.info("%-28s params %10s  latency %s ms", k, f"{v.get('n_parameters', 0):,}", f"{lat:.2f}" if lat else "-")
    return R
