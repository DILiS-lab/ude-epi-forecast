#!/usr/bin/env bash
# log_mse experiment: one arm, 1000 starts, on allegro.
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root (/data/scratch/$USER/ude-epi-forecast):
#   nohup bash experiments/log_mse/run.sh > logs/log_mse.log 2>&1 &
#
# Results: multirun/log_mse/<stamp>/{0..999}/ plus ode_init_*.csv/.json
# Extra Hydra overrides are passed on, e.g. ode_init.n_starts=4 for a test.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"   # uv's install dir; not on PATH in non-interactive shells
mkdir -p logs

REPO="$(pwd)"
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
OUT="multirun/log_mse/${STAMP}"

echo "$(date +%H:%M) log_mse -> ${OUT}"
uv run python run_forecast.py presets=log_mse_fit \
  launchers=slurm \
  hydra.launcher.partition=small \
  hydra.launcher.timeout_min=20 \
  hydra.launcher.mem_gb=null \
  +hydra.launcher.additional_parameters.mem=1900M \
  "hydra.launcher.setup=['source ${REPO}/.venv/bin/activate','export JAX_PLATFORMS=cpu','export MPLBACKEND=Agg']" \
  "hydra.sweep.dir=${OUT}" \
  "$@"
echo "$(date +%H:%M) log_mse done"
