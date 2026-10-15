"""
Loading a trained model (src/utils/load_run.py: load_model).

A model reloaded from its run folder must be exactly the trained model: re-running the
evaluation on it gives the same predictions the run saved.
"""
import subprocess
from pathlib import Path
import numpy as np
import pytest
from src.utils.load_run import load_model
from src.utils.post_run_analysis import build_run_analysis

# tests/ is a subfolder of the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_saved_model_reloads_to_the_same_predictions(tmp_path):
    """
    Train a tiny run, reload its model with load_model, and check the reloaded model's
    predictions equal the ones the run saved, exactly.
    """
    run_dir = tmp_path / "RELOAD_TEST"

    cmd = [
        "uv", "run", "python", "run_forecast.py",  # CLI commands
        "presets=basic_run",

        # force Hydra run into pytest's temp directory
        "hydra.mode=RUN", # not multi
        f"hydra.run.dir={run_dir}",

        # tiny training
        "training.num_epochs=3",
        "training.patience=4",
        "training.print_every=4",

        # silence all output and external services
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, check=False)

    model, loaded_run, exp_data = load_model(run_dir)
    analysis, _ = build_run_analysis(cfg=loaded_run.cfg, exp_data=exp_data, model=model)

    np.testing.assert_array_equal(analysis["preds_raw"], loaded_run.results["preds_raw"])
