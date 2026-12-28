#!/usr/bin/env bash
# Waning immunity experiment on wastewater: a small test on Fulton, influenza A (see waning_experiment_design.md)
#
#   DRY_RUN=1 bash experiments/early_outbreak_detect_waning_immunity/waning_fulton_run.sh   # only print
#   bash experiments/early_outbreak_detect_waning_immunity/waning_fulton_run.sh             # all runs
#
# UDE(SEIR) against UDE(SEIRS), parameter_additive, network corrects beta. Every combination of
#   RATES="300 10"          start of the shedding rate: about 1 % or 35 % of the people recover by the end
#   GAMMAS="fixed trained"  gamma fixed at 0.208, or trained
#
# N_STARTS=2 changes the number of starts. Anything after the script name goes to every run, e.g.
# launchers=local training.num_epochs=300 for a small test on a laptop.
# Run it inside tmux: it waits until all jobs are done. Then: waning_eval.sh <stamp>
set -euo pipefail
cd "$(dirname "$0")/../.."             # go to the repo root, wherever the repo is
export PATH="$HOME/.local/bin:$PATH"   # where uv is installed on allegro

N_STARTS=${N_STARTS:-50}
RATES=${RATES:-"300 10"}
GAMMAS=${GAMMAS:-"fixed trained"}
CUTOFFS="19,37,56,74,93,112,130"       # 150 days in 8 equal parts, as for the other datasets
OUT="multirun/early_outbreak_detect_waning_immunity/$(date +%Y-%m-%d_%H-%M-%S)_fulton"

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

for rate in ${RATES}; do
    for gamma in ${GAMMAS}; do
        case "${gamma}" in
            fixed)   gamma_overrides="priors.prior.gamma.trainable=false priors.prior.gamma.start_dist=null" ;;
            trained) gamma_overrides="" ;;
            *) echo "unknown gamma: ${gamma}"; exit 1 ;;
        esac
        common="presets=waning_fulton ode_init.n_starts=${N_STARTS} experiments.train_end=${CUTOFFS}
            architecture=parameter_additive_ww priors.rho_init=${rate} ${gamma_overrides}"
        # no quotes around ${common}: it has to split into separate overrides
        launch "fulton_rate${rate}_gamma_${gamma}/waning_on"  ${common} priors=seirs_fulton_waning    "$@"
        launch "fulton_rate${rate}_gamma_${gamma}/waning_off" ${common} priors=seirs_fulton_no_waning "$@"
    done
done
wait
