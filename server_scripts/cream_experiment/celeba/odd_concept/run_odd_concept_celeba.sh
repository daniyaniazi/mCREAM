#!/usr/bin/env bash
set -euo pipefail

cd ~/mCREAM
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec /home/dani00003/miniconda3/envs/mcream/bin/python simple_main.py \
  --config all_configs/odd_concept/celeba_rosy_cheeks/CREAM_celeba_odd_concept_rosy_cheeks.yaml
