#!/usr/bin/env bash
# N-conservation failure-mode experiment: generate data, run all arms, make figures.
# Run from the repo root:  bash experiments/n_conservation/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# Start from empty output dirs: Hydra does not clear a reused fixed dir, and step 4
# globs every *_results.npz in them, so leftovers from earlier runs would be plotted.
rm -rf multirun/nconservation outputs/nconservation_repair

# 1. (Re)generate the synthetic dataset: daily new cases from an SIR with an extra
#    sigma/N * S * I^2 infection term. Writes
#    data/synth_from_this_repo/sir_quad_nconservation.csv
uv run python scripts/gen_synth_from_prior.py

# 2. Three-way comparison (all perturbative corrections on a plain SIR prior), plus a
#    pure-prior baseline: parameter- / process- / derivative-correcting.
#    MULTIRUN -> multirun/nconservation/{0,1,2,3}/
#    (fixed dir, set via hydra.sweep.dir in configs/presets/nconservation.yaml)
uv run python run_forecast.py -m presets=nconservation

# 3. Repair arm: derivative-correcting UDE + soft mass-conservation penalty.
#    Fixed dir -> outputs/nconservation_repair/. Passed on the CLI because
#    configs/config.yaml's own hydra.run.dir is merged after the preset and wins.
uv run python run_forecast.py presets=nconservation_repair hydra.run.dir=outputs/nconservation_repair

# 4. Collect all runs and build the figures in experiments/n_conservation/figures/
uv run python experiments/n_conservation/collect_and_plot.py \
    multirun/nconservation/*/nconservation_*_results.npz \
    outputs/nconservation_repair/nconservation_repair_*_results.npz

echo "Done. See experiments/n_conservation/figures/"
