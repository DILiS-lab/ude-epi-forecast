#!/usr/bin/env bash
# Copy this working tree (uncommitted changes and .git included) to the allegro cluster.
#
#   ./scripts/sync_allegro.sh            # sync
#   ./scripts/sync_allegro.sh --dry-run  # show what would change, copy nothing
#
# Then on allegro (submit only; compute jobs on the login node get killed):
#   cd /data/scratch/$USER/ude-epi-forecast
#   uv sync                              # only when dependencies changed
#   uv run python run_forecast.py ... launchers=slurm
#
# .git is copied so runs on allegro still record the commit and the uncommitted diff.
# Environments and run outputs are excluded (and, being excluded, never deleted on allegro).
# Excludes are by name, not .gitignore: some git-ignored configs are used by runs.
#
# Override the target with ALLEGRO_USER / ALLEGRO_HOST / ALLEGRO_DIR.
set -euo pipefail

USER_REMOTE="${ALLEGRO_USER:-ukaya}"
HOST="${ALLEGRO_HOST:-allegro.imp.fu-berlin.de}"
DIR="${ALLEGRO_DIR:-/data/scratch/${USER_REMOTE}/ude-epi-forecast}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rsync -az --delete --human-readable --itemize-changes "$@" \
  --exclude '.venv/' --exclude 'venv/' --exclude 'env/' \
  --exclude 'outputs/' --exclude 'multirun/' --exclude 'saved_runs/' --exclude 'logs/' \
  --exclude 'wandb/' --exclude 'mlruns/' --exclude 'mlflow.db' \
  --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.ipynb_checkpoints/' \
  --exclude '.DS_Store' --exclude '.claude/' --exclude '.vscode/' \
  "${REPO_ROOT}/" "${USER_REMOTE}@${HOST}:${DIR}/"

echo "synced ${REPO_ROOT} -> ${USER_REMOTE}@${HOST}:${DIR}"
