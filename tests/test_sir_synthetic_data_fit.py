"""
This is a pytest for a fully known case that must work,
if this doesn't work something is wired up wrong


Must-work case: the SIR prior with the exact generating values of the SIR synthetic dataset
(beta = 0.2, gamma = 0.1, z0 = (1000, 10, 0)).

Paths:
    preset:          configs/presets/sir_synthetic.yaml
    prior config:    configs/priors/sir_synthetic.yaml
    data config:     configs/data/sir_synthetic.yaml
    dataset:         data/simbaml_synthetic/SIR_full_0.csv   (column Infected)
    entry point:     main.py
    prediction maps: src/models/model_utils/prediction_maps.py   (PredictState)

With the true values the prior alone reproduces the data, so any misfit at the start comes
from the pipeline (data loading, scaling, z0, prediction map) or from the NN not starting
near zero. The data is the I compartment, so every architecture must predict a state:
pure_prior_state already does; the UDEs get their prediction map swapped on the command line.

the state prediction overrides the prediction declaration in ude architecture into :

prediction:
  _target_: src.models.model_utils.prediction_maps.PredictState
  idx: 1

"""
import subprocess
from pathlib import Path

import numpy as np
import pytest

# swap a UDE's flow prediction map for the I state (idx 1 in SIR's S, I, R order);
# at the moment only set up for SIR because the synthetic data was made with SIR
# flow_index is deleted because PredictState does not accept it
STATE_PREDICTION = [
    "architecture.model.prediction._target_=src.models.model_utils.prediction_maps.PredictState",
    "~architecture.model.prediction.flow_index",
    "+architecture.model.prediction.idx=1",
]



# obv not the replacement UDE because this isn't a training test
# each entry is a tuple override
# parameterize makes the pytest work over the set of these tuples
@pytest.mark.parametrize("architecture, prediction_overrides", [
    ("pure_prior_state",     []),  # already has the right predicition map
    ("process_perturbative", STATE_PREDICTION),
    ("parameter_additive",   STATE_PREDICTION),
    ("derivative_additive",  STATE_PREDICTION),
    ("parameter_perturbative",  STATE_PREDICTION),
])
def test_exact_prior_starts_on_the_data(tmp_path, architecture, prediction_overrides):
    """
    lr = 0, so the run keeps its starting values and the metrics measure the start.
    RMSE is in people (Infected); the data peaks at ~160. The prior alone gives ~0.1,
    which is solver tolerance against how the dataset was generated.
    """
    run_dir = tmp_path / architecture
    repo_root = Path(__file__).resolve().parents[1]

    cmd = [
        # this will run in the command line, one run per architecture
        # that's what mark.parameterize does
        "uv", "run", "python", "main.py",
        "presets=sir_synthetic",
        f"architecture={architecture}",  # override the key with a value
        *prediction_overrides,

        # force a single Hydra run into pytest's temp directory
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",

        # one epoch at lr 0: no parameter moves
        "training.num_epochs=1",
        "training.optimizer.learning_rate.init_value=0.0",
        "training.print_every=9",

        # silence all output
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
    ]

    result = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, check=False)
    assert result.returncode == 0, f"{architecture}: pipeline failed:\n{result.stderr}"

    result_files = list(run_dir.glob("*_results.npz"))
    assert len(result_files) == 1, f"{architecture}: expected one results file, found {len(result_files)}"

    with np.load(result_files[0]) as npz:
        train_rmse = float(np.sqrt(npz["train/mse"]))
        forecast_rmse = float(np.sqrt(npz["forecast/mse"]))

    assert train_rmse < 0.5, f"{architecture}: train RMSE {train_rmse:.3f} people"
    assert forecast_rmse < 0.5, f"{architecture}: forecast RMSE {forecast_rmse:.3f} people"
