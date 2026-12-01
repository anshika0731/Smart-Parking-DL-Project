"""Download the real PKLot dataset (CC BY 4.0, Almeida et al., 2015).

Option A (default) — official UFPR archive, original XML annotations (~4.6 GB):
    python scripts/download_pklot.py
Option B — Hugging Face mirror (Voxel51/PKLot) through FiftyOne, converted to
our manifest directly (needs `pip install fiftyone huggingface_hub`):
    python scripts/download_pklot.py --source hf

After either option run:  python -m smartpark.cli prepare
(Option B writes the manifest itself, so then run:  python -m smartpark.cli prepare --skip-scan)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URLS = [
    "http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz",
    "https://web.inf.ufpr.br/vri/databases/PKLot.tar.gz",
]


def progress(block, bsize, total):
    done = block * bsize
    if total > 0:
        pct = min(100, done * 100 / total)
        sys.stdout.write(f"\r  {done / 2**30:.2f} / {total / 2**30:.2f} GB ({pct:.1f}%)")
        sys.stdout.flush()


def official(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    tar = dest / "PKLot.tar.gz"
    if not tar.exists():
        for url in URLS:
            try:
                print(f"downloading {url}")
                urllib.request.urlretrieve(url, tar.with_suffix(".part"), progress)
                tar.with_suffix(".part").rename(tar)
                print()
                break
            except Exception as e:  # noqa: BLE001
                print(f"\n  failed: {e}")
        else:
            sys.exit("Could not download PKLot. Download it manually from "
                     "https://web.inf.ufpr.br/vri/databases/parking-lot-database/ and place PKLot.tar.gz in " + str(dest))
    print("extracting (this takes a few minutes)...")
    with tarfile.open(tar) as t:
        members = [m for m in t.getmembers() if "PKLotSegmented" not in m.name]  # we crop our own patches
        t.extractall(dest, members=members, filter="data")
    print(f"done -> {dest}. Next: python -m smartpark.cli prepare")


def huggingface(dest: Path, processed: Path) -> None:
    try:
        from fiftyone.utils.huggingface import load_from_hub
    except ImportError:
        sys.exit("pip install fiftyone huggingface_hub   (needed for --source hf)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from smartpark.data.pklot import records_from_fiftyone, write_manifest

    ds = load_from_hub("Voxel51/PKLot", dataset_dir=str(dest))
    write_manifest(records_from_fiftyone(ds), processed)
    print(f"manifest written to {processed}. Images live under {dest}.")
    print("Next: python -m smartpark.cli prepare --skip-scan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["official", "hf"], default="official")
    ap.add_argument("--dest", default="data/raw/PKLot")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    if shutil.disk_usage(".").free < 12 * 2**30:
        print("warning: less than 12 GB free disk space")
    (official if a.source == "official" else lambda d: huggingface(d, Path(a.processed)))(Path(a.dest))
