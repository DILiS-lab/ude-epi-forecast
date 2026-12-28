#!/usr/bin/env bash
# Waning immunity experiment: summaries and analysis tables of the finished runs, as Slurm jobs (see waning_experiment_design.md)
#
#   bash experiments/early_outbreak_detect_waning_immunity/waning_eval.sh <stamp>
#
# <stamp> is the folder in multirun/early_outbreak_detect_waning_immunity/, e.g. 2026-12-25_21-42-02.
# Every launch already gets a summary job by itself. This script submits the ones that are missing,
# e.g. because the job landed on a broken node. Run it once all training jobs are done.
# It also submits analyze.py load, which writes analysis/runs.csv and analysis/curves.npz.
#
#   DRY_RUN=1               only print
#   EXCLUDE="cmp[212-215]"  nodes to avoid
set -euo pipefail
cd "$(dirname "$0")/../.."             # go to the repo root, wherever the repo is

STAMP=${1:?"which results? usage: waning_eval.sh <stamp>"}
RESULTS="multirun/early_outbreak_detect_waning_immunity/${STAMP}"
[[ -d "${RESULTS}" ]] || { echo "no such folder: ${RESULTS}"; exit 1; }

for launch in "${RESULTS}"/*/*/; do
    launch=${launch%/}
    name=${launch#"${RESULTS}"/}
    if compgen -G "${launch}/aggregate_*/sweep_summary.csv" > /dev/null; then
        echo "has a summary  ${name}"
        continue
    fi
    # the launch made an empty aggregate folder when it started: use that one
    out=$(compgen -G "${launch}/aggregate_*/" | head -1 || true)
    job="MPLBACKEND=Agg JAX_PLATFORMS=cpu .venv/bin/python -m src.utils.hydra_aggregator ${launch} --aggregator horizon ${out:+--out-dir ${out%/}}"
    if [[ -n "${DRY_RUN:-}" ]]; then echo "would submit   ${name}: ${job}"; continue; fi
    id=$(sbatch --parsable --job-name=aggregate --partition=small --account=dilis --mem=16G --time=02:00:00 \
        ${EXCLUDE:+--exclude="${EXCLUDE}"} --output="${launch}/aggregate_%j.log" --wrap "${job}")
    echo "submitted ${id}  ${name}"
done

job="JAX_PLATFORMS=cpu .venv/bin/python experiments/early_outbreak_detect_waning_immunity/analyze.py load ${RESULTS}"
if [[ -n "${DRY_RUN:-}" ]]; then echo "would submit   analyze: ${job}"; exit 0; fi
id=$(sbatch --parsable --job-name=analyze --partition=small --account=dilis --mem=16G --time=01:00:00 \
    ${EXCLUDE:+--exclude="${EXCLUDE}"} --output="${RESULTS}/analyze_%j.log" --wrap "${job}")
echo "submitted ${id}  analyze"
