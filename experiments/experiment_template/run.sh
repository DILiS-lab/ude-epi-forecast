#!/usr/bin/env bash
# TODO name of the experiment: launches the runs (see experiment_design.md)
#
#   DRY_RUN=1 bash experiments/<folder>/run.sh      # only print the commands
#   LOCAL=1 bash experiments/<folder>/run.sh        # small test on a laptop: 2 starts, 200 epochs
#   bash experiments/<folder>/run.sh                # pilot on the cluster: 20 starts
#   N_STARTS=100 bash experiments/<folder>/run.sh   # full run
#
# DATASETS="covid", VARIANTS="standard" and MODELS=pure_prior run only those. Anything after the script name goes
# to every run, e.g. training.num_epochs=300.
# On the cluster, run it inside tmux: it waits until all jobs are done and then collects the results (eval.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EXPERIMENT="$(basename "${HERE}")"     # the results folder gets the name of this folder
cd "${HERE}/../.."                     # repo root
export PATH="$HOME/.local/bin:$PATH"   # where uv is installed on allegro

# ---------------------------------------------------------------- settings: TODO change these
# The example asks: does curriculum training help?

PRESET=experiment_template
MODELS=${MODELS:-parameter_additive}                # names from configs/architecture, separated by commas
DATASETS=${DATASETS:-"covid synthetic"}
VARIANTS=${VARIANTS:-"standard curriculum"}         # what you compare, one folder of runs each

# what makes each variant different
variant_overrides() {
    case "$1" in
        standard)   echo "training=standard" ;;
        curriculum) echo "training=curriculum" ;;
        # a scan over settings is one variant with a sweep. Also add the keys to SCAN in analyze.py:
        # scan)     echo "nn.width_size=16,64 nn.depth=1,2,3" ;;
        # to compare UDE constructions: one variant without overrides, and all constructions in MODELS:
        # scan)     echo "" ;;
        *) echo "unknown variant: $1" >&2; return 1 ;;
    esac
}

# data, prior, forecast horizon and training cut-offs
dataset_overrides() {
    # E and I come from the table of starts, so the prior must not draw them itself
    local seir="priors=seir_literature_z0 priors.z0.E.random_init=false priors.z0.I.random_init=false"
    case "$1" in
        covid)     echo "${seir} data=covid_counts_max experiments.horizon=12 experiments.train_end=25,50,74" ;;
        synthetic) echo "${seir} data=seir_incidence data.modelling_space.y_scaler=max
            experiments.horizon=12 experiments.train_end=25,50,74" ;;
        *) echo "unknown dataset: $1" >&2; return 1 ;;
    esac
}

# ---------------------------------------------------------------- launching: no need to change

if [[ -n "${LOCAL:-}" ]]; then
    N_STARTS=${N_STARTS:-2}
    where="launchers=local training.num_epochs=200"
else
    N_STARTS=${N_STARTS:-20}
    where="hydra.launcher.timeout_min=240"
fi
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
OUT="multirun/${EXPERIMENT}/${STAMP}"

for dataset in ${DATASETS}; do
    data=$(dataset_overrides "${dataset}")
    for variant in ${VARIANTS}; do
        overrides=$(variant_overrides "${variant}")
        # no quotes around the variables: they have to split into separate overrides
        command=(uv run python main.py presets=${PRESET} ode_init.n_starts=${N_STARTS} ${data} ${overrides}
                 architecture=${MODELS} ${where} "$@")
        if [[ -n "${DRY_RUN:-}" ]]; then echo "${command[*]}"; echo; continue; fi
        log="${OUT}/${dataset}/${variant}.log"
        mkdir -p "$(dirname "${log}")"
        echo "started ${dataset}/${variant}"
        { "${command[@]}" "hydra.sweep.dir=${OUT}/${dataset}/${variant}" > "${log}" 2>&1 \
            && echo "done    ${dataset}/${variant}" || echo "FAILED  ${dataset}/${variant}, see ${log}"; } &
    done
done
wait
[[ -n "${DRY_RUN:-}" ]] || bash "${HERE}/eval.sh" "${STAMP}"
