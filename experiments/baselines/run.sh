#!/usr/bin/env bash
# Baselines experiment (experiments/baselines/README.md): persistence, five LSTM ensemble arms
# (mse + four observation models) and the log-normal UDE, on allegro. 1000 members per ensemble.
#
# From your Mac:   ./scripts/sync_allegro.sh
# Then on allegro, from the repo root (/data/scratch/$USER/ude-epi-forecast):
#   nohup bash experiments/baselines/run.sh > logs/baselines.log 2>&1 &
#
# The login node only submits and waits; all training runs on compute nodes. The arms run side by
# side (each in the background, output in logs/baselines_<stamp>_<arm>.log), so the Slurm queue
# wait is paid once; PARALLEL=0 runs them one after the other instead.
# The script exits non-zero if any arm fails.
# Each Slurm job of an ensemble arm trains ROWS_PER_JOB members (ode_init.rows_per_job) on WORKERS
# CPUs (ode_init.workers threads, hydra.launcher.cpus_per_task): it compiles once and trains the
# rest with that program. TIMEOUT_MIN and MEM are per job: the UDE's values from the
# deep-ensembles runs. The LSTM's cost per member is not measured yet: time a few first, e.g.
#   ARMS="lstm_mse lstm_log_normal" bash experiments/baselines/run.sh ode_init.n_starts=32
# and set TIMEOUT_MIN / MEM from the chunks' chunk_info.json (wall_time_s, peak_mem_mb).
# Persistence is one job of its own (no members, nothing trained), without the chunk settings.
# Threads need the master panel off (not thread-safe); launchers=slurm turns it on.
# Results: multirun/baselines/<stamp>/<arm>/{0..999}/ (one folder per member), plus
# chunk_<job>/ (chunk.log, chunk_info.json) per job; the UDE arm also ode_init_*.csv/.json.
# Extra Hydra overrides are passed on to every ensemble arm, e.g. ode_init.n_starts=10 for a test.
# ARMS="lstm_log_normal ude_log_normal" runs those arms only; STAMP=<stamp> adds them to an
# existing folder.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"   # uv's install dir; not on PATH in non-interactive shells
mkdir -p logs

REPO="$(pwd)"
ARMS=${ARMS:-"persistence lstm_mse lstm_gaussian lstm_gaussian_hetero lstm_negative_binomial lstm_log_normal ude_log_normal"}
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
OUT="multirun/baselines/${STAMP}"
ROWS_PER_JOB=${ROWS_PER_JOB:-125}   # 1000 members -> 8 jobs per arm
WORKERS=${WORKERS:-8}
TIMEOUT_MIN=${TIMEOUT_MIN:-15}      # per job; the UDE's ~3.5 min (deep ensembles), LSTM untimed
MEM=${MEM:-3G}                      # per job; the UDE's 125-member jobs
PARALLEL=${PARALLEL:-1}
SETUP="hydra.launcher.setup=['source ${REPO}/.venv/bin/activate','export JAX_PLATFORMS=cpu','export MPLBACKEND=Agg']"

run_arm() {
  local arm=$1; shift
  echo "$(date +%H:%M) arm ${arm} -> ${OUT}/${arm}"
  if [[ "${arm}" == persistence ]]; then
    # one run, seconds: no chunks, no extra overrides (ode_init.* would not exist)
    uv run python main.py presets=baselines_persistence \
      launchers=slurm \
      hydra.launcher.partition=small \
      hydra.launcher.timeout_min=5 \
      hydra.launcher.mem_gb=null \
      +hydra.launcher.additional_parameters.mem=1G \
      "${SETUP}" \
      "hydra.sweep.dir=${OUT}/${arm}"
  else
    uv run python main.py presets="baselines_${arm}" \
      launchers=slurm \
      hydra.launcher.partition=small \
      ode_init.rows_per_job=${ROWS_PER_JOB} \
      ode_init.workers=${WORKERS} \
      hydra.launcher.cpus_per_task=${WORKERS} \
      hydra.launcher.timeout_min=${TIMEOUT_MIN} \
      hydra.launcher.mem_gb=null \
      +hydra.launcher.additional_parameters.mem=${MEM} \
      experiments.plotting.master_panel=false \
      "${SETUP}" \
      "hydra.sweep.dir=${OUT}/${arm}" \
      "$@"
  fi
  echo "$(date +%H:%M) arm ${arm} done"
}

if [[ "${PARALLEL}" == 0 ]]; then
  for arm in ${ARMS}; do run_arm "${arm}" "$@"; done
  exit 0
fi

# set -e does not reach background jobs: wait on each one and collect the failures.
declare -A PIDS=()
for arm in ${ARMS}; do
  log="logs/baselines_${STAMP}_${arm}.log"
  run_arm "${arm}" "$@" > "${log}" 2>&1 &
  PIDS[${arm}]=$!
  echo "$(date +%H:%M) arm ${arm} started (pid $!, log ${log})"
done
FAILED=()
for arm in ${ARMS}; do
  if wait "${PIDS[${arm}]}"; then
    echo "$(date +%H:%M) arm ${arm} done"
  else
    rc=$?
    echo "$(date +%H:%M) arm ${arm} FAILED (exit ${rc}), see logs/baselines_${STAMP}_${arm}.log"
    FAILED+=("${arm}")
  fi
done
if (( ${#FAILED[@]} )); then
  echo "failed arms: ${FAILED[*]}"
  exit 1
fi
echo "$(date +%H:%M) all arms done -> ${OUT}"
