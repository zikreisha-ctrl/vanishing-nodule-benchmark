#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-classical}"

echo "[reproduce] installing deps…"
pip install -q -r requirements.txt

echo "[reproduce] running tests…"
pytest tests/ -q

echo "[reproduce] running sweep (${MODE})…"
if [[ "$MODE" == "deep" ]]; then
    python -m src.evaluate --config configs/experiment.yaml \
        --denoisers none,nlm,tv,dncnn,unet
else
    python -m src.evaluate --config configs/experiment.yaml \
        --denoisers none,nlm,tv
fi

echo "[reproduce] generating figures…"
python -m src.visualize --config configs/experiment.yaml --results results

echo "[reproduce] paper-ready analysis…"
python -m src.analysis --config configs/experiment.yaml --results results

echo "[reproduce] done. Outputs in results/tables/ and results/figures/"
