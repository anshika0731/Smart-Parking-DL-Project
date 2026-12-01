#!/usr/bin/env bash
# Full pipeline on synthetic PKLot-format data — verifies the installation in ~10 min on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m pytest -q
python -m smartpark.cli synth   -c configs/smoke.yaml --days 6
python -m smartpark.cli prepare -c configs/smoke.yaml
python -m smartpark.cli all     -c configs/smoke.yaml
echo "Open experiments_smoke/dashboard.html"
