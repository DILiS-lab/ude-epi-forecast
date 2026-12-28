#!/usr/bin/env bash
# Collects all finished runs of one launch into <results>/analysis (runs.csv, curves.npz).
# run.sh calls it at the end. Run it by hand if run.sh was interrupted:
#
#   bash experiments/<folder>/eval.sh <stamp>       # <stamp> = folder in multirun/<folder>/
#
# With Slurm it submits a job (EXCLUDE="cmp[212-215]" avoids broken nodes), without Slurm it runs here.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EXPERIMENT="$(basename "${HERE}")"
cd "${HERE}/../.."
export PATH="$HOME/.local/bin:$PATH"

STAMP=${1:?"which results? usage: eval.sh <stamp>"}
RESULTS="multirun/${EXPERIMENT}/${STAMP}"
[[ -d "${RESULTS}" ]] || { echo "no such folder: ${RESULTS}"; exit 1; }

if command -v sbatch > /dev/null; then
    id=$(sbatch --parsable --job-name=analyze --partition=small --account=dilis --mem=16G --time=01:00:00 \
        ${EXCLUDE:+--exclude="${EXCLUDE}"} --output="${RESULTS}/analyze_%j.log" \
        --wrap "JAX_PLATFORMS=cpu .venv/bin/python experiments/${EXPERIMENT}/analyze.py load ${RESULTS}")
    echo "submitted ${id}, writes ${RESULTS}/analysis"
else
    uv run python "experiments/${EXPERIMENT}/analyze.py" load "${RESULTS}"
fi
