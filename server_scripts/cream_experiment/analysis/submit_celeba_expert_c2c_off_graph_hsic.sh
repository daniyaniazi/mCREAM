#!/usr/bin/env bash
set -euo pipefail

chmod +x server_scripts/cream_experiment/analysis/run_celeba_expert_c2c_off_graph_hsic.sh
condor_submit server_scripts/cream_experiment/analysis/celeba_expert_c2c_off_graph_hsic_job.sub