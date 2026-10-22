#!/usr/bin/env bash
# N-conservation failure-mode experiment: generate data, run all arms over N_SEEDS
# seeds, make figures.
# Run from the repo root:  bash experiments/n_conservation/run.sh
# Fewer seeds (e.g. a quick check):  N_SEEDS=10 bash experiments/n_conservation/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

N_SEEDS="${N_SEEDS:-100}"

# Start from empty output dirs: Hydra does not clear a reused fixed dir, and step 4
# reads every run in them, so leftovers from earlier runs would be plotted.
rm -rf multirun/nconservation multirun/nconservation_repair

# 1. (Re)generate the synthetic dataset: daily new cases from an SIR with an extra
#    sigma/N * S * I^2 infection term. Writes
#    data/synth_from_this_repo/sir_quad_nconservation.csv
uv run python scripts/gen_synth_from_prior.py

# 2. Three-way comparison (all perturbative corrections on a plain SIR prior), plus a
#    pure-prior baseline: parameter- / process- / derivative-correcting, one run per
#    (arm, seed). MULTIRUN -> multirun/nconservation/<job>/
#    (fixed dir, set via hydra.sweep.dir in configs/presets/nconservation.yaml)
uv run python run_forecast.py -m presets=nconservation "experiments.seed=range(0,${N_SEEDS})"

# 3. Repair arm: derivative-correcting UDE + soft mass-conservation penalty, same seeds.
#    MULTIRUN -> multirun/nconservation_repair/<job>/
uv run python run_forecast.py -m presets=nconservation_repair "experiments.seed=range(0,${N_SEEDS})"

# 4. Collect all runs (median and spread across seeds), write the figures and the
#    summary table into experiments/n_conservation/figures/
uv run python experiments/n_conservation/collect_and_plot.py \
    multirun/nconservation multirun/nconservation_repair

echo "Done. See experiments/n_conservation/figures/"
