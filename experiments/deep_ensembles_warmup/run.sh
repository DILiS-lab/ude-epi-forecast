#!/usr/bin/env bash
# Deep ensembles with a mean-only warm-up: each of the four observation-model arms of
# deep_ensembles, 1000 starts, 5000 epochs in two phases (training.warmup,
# src/training/train_orchestrator.py):
#   epochs    0-2499  fit the mean only, with mse or log_mse (the noise parameters stay put)
#   epoch     2500    noise parameters fitted to the warm-up's residuals; optimizer state reset
#                     (Adam moments and learning-rate schedules start over)
#   epochs 2500-4999  everything with obs_nll, as in deep_ensembles
# Arms: <warm-up loss>_then_<noise model>, 2 x 4 = 8.
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root (/data/scratch/$USER/ude-epi-forecast):
#   nohup bash experiments/deep_ensembles_warmup/run.sh > logs/deep_ensembles_warmup.log 2>&1 &
#
# All arms are submitted at once; Slurm queues what does not fit.
# Results: multirun/deep_ensembles_warmup/<stamp>/<arm>/{0..999}/
# WARMUPS="..." / NOISES="..." restrict the arms; STAMP=<stamp> adds to an existing folder.
# Extra Hydra overrides are passed on to every arm, e.g. ode_init.n_starts=2 for a test.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs

REPO="$(pwd)"
WARMUPS=${WARMUPS:-"mse log_mse"}
NOISES=${NOISES:-"gaussian gaussian_hetero negative_binomial log_normal"}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-2500}
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
OUT="${OUT_ROOT:-multirun/deep_ensembles_warmup}/${STAMP}"

for warm in ${WARMUPS}; do
  for noise in ${NOISES}; do
    arm="${warm}_then_${noise}"
    echo "$(date +%H:%M) submit ${arm} -> ${OUT}/${arm}"
    uv run python run_forecast.py presets="deep_ensembles_${noise}" \
      +training.warmup.epochs=${WARMUP_EPOCHS} \
      +training.warmup.loss=${warm} \
      +training.warmup.noise_init=residuals \
      launchers=slurm \
      hydra.launcher.partition=small \
      hydra.launcher.timeout_min=25 \
      hydra.launcher.mem_gb=null \
      +hydra.launcher.additional_parameters.mem=1900M \
      "hydra.launcher.setup=['source ${REPO}/.venv/bin/activate','export JAX_PLATFORMS=cpu','export MPLBACKEND=Agg']" \
      "hydra.sweep.dir=${OUT}/${arm}" \
      "$@" > "logs/deep_ensembles_warmup_${STAMP}_${arm}.log" 2>&1 &
    sleep 20
  done
done
wait
echo "$(date +%H:%M) all arms done"
