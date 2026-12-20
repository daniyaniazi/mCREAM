#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/dani00003/mCREAM"
CONDA_PYTHON="/home/dani00003/miniconda3/envs/mcream/bin/python"
ANALYSIS_CONFIG="all_configs/analysis/off_graph_hsic/celeba_expert_c2c_topology_density.yaml"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$CONDA_PYTHON" scripts/analyze_off_graph_hsic_sweep.py --config "$ANALYSIS_CONFIG"