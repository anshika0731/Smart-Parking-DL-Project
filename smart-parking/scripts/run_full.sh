#!/usr/bin/env bash
# Full experiments on the real PKLot dataset (use a GPU, e.g. Google Colab T4).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
[ -d data/raw/PKLot ] || python scripts/download_pklot.py
python -m smartpark.cli prepare            # parse, split by day, build patches/masks/YOLO/time series
python -m smartpark.cli all                # scratch -> classify -> segment -> detect -> convviz -> forecast -> vae -> gan -> integrate -> benchmark -> dashboard
python -m smartpark.cli yolo || true       # optional: pip install ultralytics
# cross-lot generalisation of the whole pipeline (re-split holding out UFPR05):
python -m smartpark.cli prepare -o data.split.mode=cross_lot -o paths.processed=data/processed_crosslot
python -m smartpark.cli classify -o paths.processed=data/processed_crosslot -o paths.experiments=experiments_crosslot
python -m smartpark.cli dashboard
echo "Results: experiments/dashboard.html"
