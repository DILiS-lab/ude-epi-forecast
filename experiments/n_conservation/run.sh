#!/usr/bin/env bash
# N-conservation failure-mode experiment: generate data, run all arms, make figures.
# Run from the repo root:  bash experiments/n_conservation/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# 1. (Re)generate the synthetic dataset: daily new cases from an SIR with an extra
#    sigma/N * S * I^2 infection term. Writes
#    data/synth_from_this_repo/sir_quad_nconservation.csv
uv run python scripts/gen_synth_from_prior.py

# 2. Three-way comparison (all additive corrections on a plain SIR prior):
#    parameter- / flow- / derivative-correcting. MULTIRUN -> multirun/<date>/<time>/{0,1,2}/
uv run python run_forecast.py -m presets=nconservation

# 3. Repair arm: derivative-correcting UDE + soft mass-conservation penalty.
uv run python run_forecast.py presets=nconservation_repair

# 4. Collect all runs and build the figures in experiments/n_conservation/figures/
uv run python experiments/n_conservation/collect_and_plot.py

echo "Done. See experiments/n_conservation/figures/"
