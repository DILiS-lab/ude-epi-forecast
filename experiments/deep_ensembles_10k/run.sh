#!/usr/bin/env bash
# Deep ensembles at 10000 epochs: the five deep_ensembles arms (mse + four observation models),
# 1000 starts each, with training.num_epochs=10000 (and patience=10000: no early stopping).
# Everything else is the arm's deep_ensembles preset.
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root (/data/scratch/$USER/ude-epi-forecast):
#   nohup bash experiments/deep_ensembles_10k/run.sh > logs/deep_ensembles_10k.log 2>&1 &
#
# All arms are submitted at once (one submitit launcher per arm, in the background); Slurm queues
# what does not fit. Results: multirun/deep_ensembles_10k/<stamp>/<arm>/{0..999}/
# ARMS="..." runs those arms only; STAMP=<stamp> adds them to an existing folder. Extra Hydra
# overrides are passed on to every arm, e.g. ode_init.n_starts=2 for a test.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"   # uv's install dir; not on PATH in non-interactive shells
mkdir -p logs

REPO="$(pwd)"
ARMS=${ARMS:-"mse gaussian gaussian_hetero negative_binomial log_normal"}
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
OUT="${OUT_ROOT:-multirun/deep_ensembles_10k}/${STAMP}"

for arm in ${ARMS}; do
  echo "$(date +%H:%M) submit ${arm} -> ${OUT}/${arm}"
  uv run python run_forecast.py presets="deep_ensembles_${arm}" \
    training.num_epochs=10000 \
    training.patience=10000 \
    launchers=slurm \
    hydra.launcher.partition=small \
    hydra.launcher.timeout_min=45 \
    hydra.launcher.mem_gb=null \
    +hydra.launcher.additional_parameters.mem=1900M \
    "hydra.launcher.setup=['source ${REPO}/.venv/bin/activate','export JAX_PLATFORMS=cpu','export MPLBACKEND=Agg']" \
    "hydra.sweep.dir=${OUT}/${arm}" \
    "$@" > "logs/deep_ensembles_10k_${STAMP}_${arm}.log" 2>&1 &
  sleep 20   # let each launcher write the starts table before the next one starts
done
wait
echo "$(date +%H:%M) all arms done"
