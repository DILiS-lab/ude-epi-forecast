#!/usr/bin/env bash
# Waning immunity experiment: launches the runs on allegro (see waning_experiment_design.md)
#
#   DRY_RUN=1 bash experiments/early_outbreak_detect_waning_immunity/waning_immunity_run.sh     # only print
#   bash experiments/early_outbreak_detect_waning_immunity/waning_immunity_run.sh               # pilot
#   N_STARTS=150 bash experiments/early_outbreak_detect_waning_immunity/waning_immunity_run.sh  # full run
#
# UQ=1 in front runs the second opinion: negative binomial noise, on covid and ebola only.
# DATASETS="covid ebola" runs only those datasets. DATASETS=influenza is an extra control, not in the default.
# UDES=parameter_perturbative runs other UDEs than the two below (names from configs/architecture,
# separated by commas). pure_prior always runs too.
# Anything after the script name goes to every run, e.g. launchers=local training.num_epochs=300 for a
# small test on a laptop.
# Run it inside tmux: it waits until all jobs are done.
set -euo pipefail
cd "$(dirname "$0")/../.."             # go to the repo root, wherever the repo is
export PATH="$HOME/.local/bin:$PATH"   # where uv is installed on allegro

N_STARTS=${N_STARTS:-20}               # pilot 20, full run 150
UDES=${UDES:-parameter_additive,process_perturbative}
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
if [[ -n "${UQ:-}" ]]; then
    PRESET=early_outbreak_waning_sirs_uq
    DATASETS=${DATASETS:-"covid ebola"}
    STAMP="${STAMP}_uq"
else
    PRESET=early_outbreak_waning_sirs
    DATASETS=${DATASETS:-"covid ebola synthetic_waning synthetic_no_waning"}
fi
OUT="multirun/early_outbreak_detect_waning_immunity/${STAMP}"
LONG_CUTOFFS="56,112,168,224,280,336,392"

# launch <name> <overrides>: one Hydra sweep in the background, output in <name>.log next to its folder
launch() {
    local name=$1; shift
    if [[ -n "${DRY_RUN:-}" ]]; then echo "uv run python main.py $*"; echo; return; fi
    local log="${OUT}/${name}.log"
    mkdir -p "$(dirname "${log}")"
    echo "started ${name}"
    { uv run python main.py "$@" "hydra.sweep.dir=${OUT}/${name}" > "${log}" 2>&1 \
        && echo "done    ${name}" || echo "FAILED  ${name}, see ${log}"; } &
}

for dataset in ${DATASETS}; do
    case "${dataset}" in
        covid)               data="data=covid_counts_max experiments.horizon=12 experiments.train_end=12,25,37,50,62,74,87" ;;
        synthetic_waning)    data="data=waning_exp_sirs experiments.horizon=56 experiments.train_end=${LONG_CUTOFFS}" ;;
        synthetic_no_waning) data="data=waning_exp_sir experiments.horizon=56 experiments.train_end=${LONG_CUTOFFS}" ;;
        # the ebola config has no scaling
        ebola)               data="data=ebola_cases_daily experiments.horizon=56 experiments.train_end=${LONG_CUTOFFS}
            data.modelling_space.y_scaler=max data.time.time_scaling=max" ;;
        # simulated with waning. Weekly inpatients: only a share of the infected, so the model gets a smaller
        # population than the config's 60 million (1 million had the best training fits in a small test)
        influenza)           data="data=influ_inpatients experiments.horizon=35 experiments.train_end=35,70,105,140,175,210,245
            data.population=1000000 data.modelling_space.y_scaler=max data.time.time_scaling=max" ;;
        *) echo "unknown dataset: ${dataset}"; exit 1 ;;
    esac
    common="presets=${PRESET} ode_init.n_starts=${N_STARTS} ${data}"

    # no quotes around ${common}: it has to split into separate overrides
    launch "${dataset}/waning_on"      ${common} priors=sirs_literature                architecture=pure_prior,${UDES} "$@"
    launch "${dataset}/waning_off"     ${common} priors=sirs_literature_no_waning      architecture=pure_prior,${UDES} "$@"
    launch "${dataset}/correct_waning" ${common} priors=sirs_literature_correct_waning architecture=${UDES} "$@"
done
wait
