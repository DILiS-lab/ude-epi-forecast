#!/usr/bin/env bash
# Multistart usefulness experiment: 1000 Latin hypercube starts on the allegro SLURM cluster.
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root (/data/scratch/$USER/ude-epi-forecast):
#   nohup bash experiments/multistart_usefulness/run.sh > logs/multistart_usefulness.log 2>&1 &
#
# The login node only submits and waits; all training runs on compute nodes.
# Results: multirun/multistart_usefulness/<date_time>/{0..999}/ plus ode_init_*.csv/.json (the starts).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"   # uv's install dir; not on PATH in non-interactive shells
mkdir -p logs

REPO="$(pwd)"

# small partition: no per-node CPU limit, so up to 256 starts run at once (submitit's
# array_parallelism). micro allows only 1 CPU per node (~24 jobs at once on allegro).
# Full runs (5000 epochs): 50-90 s each; peak memory 0.75-1.25 GB.
uv run python run_forecast.py presets=multistart_usefulness \
  launchers=slurm \
  hydra.launcher.partition=small \
  hydra.launcher.timeout_min=20 \
  hydra.launcher.mem_gb=null \
  +hydra.launcher.additional_parameters.mem=1900M \
  "hydra.launcher.setup=['source ${REPO}/.venv/bin/activate','export JAX_PLATFORMS=cpu','export MPLBACKEND=Agg']" \
  "$@"
