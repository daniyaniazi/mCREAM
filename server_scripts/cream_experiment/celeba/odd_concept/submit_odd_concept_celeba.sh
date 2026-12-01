#!/usr/bin/env bash
set -euo pipefail
cd ~/mCREAM
mkdir -p logs
condor_submit server_scripts/cream_experiment/celeba/odd_concept/submit_odd_concept_celeba.sub
condor_q
