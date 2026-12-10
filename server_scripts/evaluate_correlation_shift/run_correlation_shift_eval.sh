#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/dani00003/mCREAM"
PYTHON_BIN="/home/dani00003/miniconda3/envs/mcream/bin/python"
CONFIG_PATH="${1:?Usage: run_correlation_shift_eval.sh <config.yaml>}"

cd "$PROJECT_ROOT"
echo "HOST=$(hostname)"
nvidia-smi || true
"$PYTHON_BIN" scripts/correlation_shift_eval.py --config "$CONFIG_PATH"
echo "Correlation-shift evaluation complete."
