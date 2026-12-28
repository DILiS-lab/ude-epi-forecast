#!/usr/bin/env bash
# Construction equivalence: launches the runs on allegro (design and rule: README.md)
#
#   DRY_RUN=1 bash experiments/construction_equivalence/run.sh      # only print
#   N_STARTS=5 bash experiments/construction_equivalence/run.sh     # pilot
#   bash experiments/construction_equivalence/run.sh                # full run, 100 starts
#
# DATASETS="covid fulton" runs only those datasets.
# DATASETS=covid_seir is an extra, not in the default: SEIR on COVID-19 with network learning rate 2e-2, for the fit rates.
# Anything after the script name goes to every run, e.g. launchers=local training.num_epochs=300 for a
# small test on a laptop.
# Needs the branch waning-experiment: data/phase0 and priors/sirs_literature_no_waning.yaml.
# Run it inside tmux: it waits until all jobs are done, then submits the analysis.
set -euo pipefail
cd "$(dirname "$0")/../.."             # go to the repo root, wherever the repo is
export PATH="$HOME/.local/bin:$PATH"   # where uv is installed on allegro

N_STARTS=${N_STARTS:-100}
DATASETS=${DATASETS:-"covid fulton ebola scarlet"}
CONSTRUCTIONS=parameter_perturbative,parameter_additive,process_perturbative,process_replacement
FOLDER=experiments/construction_equivalence
OUT=${OUT:-multirun/construction_equivalence/$(date +%Y-%m-%d_%H-%M-%S)}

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
    sir="priors=sirs_literature_no_waning"
    case "${dataset}" in
        covid)   data="${sir} data=covid_counts_max experiments.horizon=12 experiments.train_end=25,37,62" ;;
        ebola)   data="${sir} data=ebola_cases_daily experiments.horizon=56 experiments.train_end=56,112,280" ;;
        scarlet) data="${sir} data=scarlet_cases_weekly experiments.horizon=28 experiments.train_end=35,49,63" ;;
        # the prior asks for random starts itself, which a multistart refuses
        covid_seir) data="priors=seir_literature_z0 priors.z0.E.random_init=false priors.z0.I.random_init=false
            data=covid_counts_max experiments.horizon=12 experiments.train_end=25,37,62
            training.optimizer.learning_rate.init_value=2e-2" ;;
        # wastewater: prediction = rho * (E + I) and loss = log_mse, as in presets/ww_infA.yaml
        fulton)  data="priors=seir_fulton_multistart data=ww_infA training.loss=log_mse
            experiments.horizon=28 experiments.train_end=45,80,110
            ~architecture.model.prediction.flow_index
            architecture.model.prediction._target_=src.models.model_utils.prediction_maps.PredictShedding
            +architecture.model.prediction.idx=[1,2] +architecture.model.prediction.rho_init=300" ;;
        *) echo "unknown dataset: ${dataset}"; exit 1 ;;
    esac
    # the waning experiment's preset (network input time, 6000 epochs, one job = all starts of one model
    # and cut-off), with another table of starts, so these are new runs
    common="hydra.searchpath=[file://${PWD}/${FOLDER}/configs] presets=early_outbreak_waning_sirs
        ode_init.n_starts=${N_STARTS} ode_init.ode_init_seed=1
        data.modelling_space.y_scaler=max data.time.time_scaling=max ${data}"

    # no quotes around ${common}: it has to split into separate overrides
    launch "${dataset}/constructions" ${common} architecture=${CONSTRUCTIONS} experiments.seed=0 "$@"
    # the yardstick: same construction and same ODE starts, other network weights
    launch "${dataset}/reseed" ${common} architecture=parameter_perturbative experiments.seed=1 "$@"
done
wait
[[ -n "${DRY_RUN:-}" ]] && exit 0

# tables and figures, on a compute node if there is Slurm
job="MPLBACKEND=Agg JAX_PLATFORMS=cpu .venv/bin/python ${FOLDER}/analyze.py ${OUT}"
if command -v sbatch > /dev/null; then
    id=$(sbatch --parsable --job-name=analyze --partition=small --account=dilis --mem=8G --time=00:30:00 \
        --output="${OUT}/analyze_%j.log" --wrap "${job}")
    echo "submitted ${id}  analysis -> ${OUT}/analysis"
else
    eval "${job}"
fi
