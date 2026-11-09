#!/usr/bin/env bash
# Multistart usefulness at many forecast origins: train_end = 15..45 (peak is day 25), each
# forecasting up to day 99, with the same starts table at every origin (same n_starts and seed).
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root:
#   nohup bash experiments/multistart_usefulness/run_origins.sh > logs/multistart_origins.log 2>&1 &
#
# One SLURM array per origin (an array may hold at most 1051 jobs on allegro); PARALLEL arrays are
# submitted at a time, so the cluster stays busy without many launcher processes on the login node.
# Results: multirun/multistart_usefulness_origins/<stamp>/train_end_<NN>/{0..N_STARTS-1}/
# Extra Hydra overrides are passed on to every origin, e.g. ode_init.n_starts=10 for a test.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs

FIRST=${FIRST:-15}
LAST=${LAST:-45}
N_STARTS=${N_STARTS:-250}
PARALLEL=${PARALLEL:-3}
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
OUT="multirun/multistart_usefulness_origins/${STAMP}"
export N_STARTS OUT

run_origin() {
  local te=$1
  bash experiments/multistart_usefulness/run.sh \
    ode_init.n_starts="${N_STARTS}" \
    experiments.train_end="${te}" \
    '+training.param_groups.kinetic.learning_rate.init_value=5e-2' \
    '+training.param_groups.initial_values.learning_rate.init_value=5e-2' \
    "hydra.sweep.dir=${OUT}/train_end_${te}" \
    "${@:2}" \
    > "logs/multistart_origins_train_end_${te}.log" 2>&1 \
    && echo "$(date +%H:%M) train_end ${te} done" \
    || echo "$(date +%H:%M) train_end ${te} FAILED (see logs/multistart_origins_train_end_${te}.log)"
}
export -f run_origin

echo "$(date +%H:%M) origins ${FIRST}..${LAST}, ${N_STARTS} starts each, ${PARALLEL} at a time -> ${OUT}"
seq "${FIRST}" "${LAST}" | xargs -P "${PARALLEL}" -I{} bash -c 'run_origin "$@"' _ {} "$@"
echo "$(date +%H:%M) all origins finished"
