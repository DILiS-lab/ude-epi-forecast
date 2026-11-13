#!/usr/bin/env bash
# Deep ensembles experiment: five arms (mse + four observation models), 1000 starts each, on allegro.
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root (/data/scratch/$USER/ude-epi-forecast):
#   nohup bash experiments/deep_ensembles/run.sh > logs/deep_ensembles.log 2>&1 &
#
# The login node only submits and waits; all training runs on compute nodes. The arms run one after
# the other (each up to 256 starts at once on the small partition).
# Results: multirun/deep_ensembles/<stamp>/<arm>/{0..999}/ plus ode_init_*.csv/.json
# Extra Hydra overrides are passed on to every arm, e.g. ode_init.n_starts=10 for a test.
# ARMS="negative_binomial log_normal" runs those arms only; STAMP=<stamp> adds them to an existing folder.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"   # uv's install dir; not on PATH in non-interactive shells
mkdir -p logs

REPO="$(pwd)"
ARMS=${ARMS:-"mse gaussian gaussian_hetero negative_binomial log_normal"}
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
OUT="multirun/deep_ensembles/${STAMP}"

for arm in ${ARMS}; do
  echo "$(date +%H:%M) arm ${arm} -> ${OUT}/${arm}"
  uv run python run_forecast.py presets="deep_ensembles_${arm}" \
    launchers=slurm \
    hydra.launcher.partition=small \
    hydra.launcher.timeout_min=20 \
    hydra.launcher.mem_gb=null \
    +hydra.launcher.additional_parameters.mem=1900M \
    "hydra.launcher.setup=['source ${REPO}/.venv/bin/activate','export JAX_PLATFORMS=cpu','export MPLBACKEND=Agg']" \
    "hydra.sweep.dir=${OUT}/${arm}" \
    "$@"
  echo "$(date +%H:%M) arm ${arm} done"
done
