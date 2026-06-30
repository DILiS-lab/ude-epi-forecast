## test full pipeline works
import subprocess
from pathlib import Path
import numpy as np
import pytest


@pytest.mark.integration
def test_forecast_pipeline_(tmp_path):
    """
    Full pipeline
    Checks that the full pipeline can run without crashing:
        config -> data -> model -> training -> analysis -> local save
    """
    ## tmp_path is a temporary directory created by pytest
    run_dir = tmp_path / "PIPELINE_TEST"
    repo_root = Path(__file__).resolve().parents[1]

    # terminal command to run it
    # ultra stripped down
    cmd = [
        "uv", "run", "python", "run_forecast.py",

        # Use the real basic preset.
        "presets=basic_run",

        # Force a single Hydra run into pytest's temp directory.
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",

        # Make training tiny.
        "training.num_epochs=10",
        "training.patience=100",
        "training.print_every=999999",

        # Make the run silent/lightweight.
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",

        # Optional config key: add if missing, override if present.
        "++experiments.lightweight=true",

        # Keep local save on, so we can check an output file exists.
        "experiments.local_save.enabled=true",
    ]

    result = subprocess.run(
        cmd,
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "✗ Run failed" not in result.stdout
    assert "✓ Run finished" in result.stdout

    # Hydra log should exist
    assert (run_dir / "run.log").exists()

    # At least one saved .npz result should exist
    result_files = list(run_dir.glob("*_results.npz"))
    assert len(result_files) == 1


@pytest.mark.integration
def test_testing_preset_outputs_finite_values(tmp_path):
    """
    Runs the full pipeline using configs/presets/testing.yaml and checks
    that the saved results contain finite, non-negative metrics.

    How this works
    --------------
    pytest's `tmp_path` fixture gives us a fresh temporary directory for each
    test run.  We launch run_forecast.py as a subprocess (the same way you
    would from the terminal), passing Hydra overrides as command-line
    arguments to keep the run tiny and silent.  After it finishes we load the
    saved .npz file and inspect the arrays directly.

    Why subprocess?
    ---------------
    Hydra's @main decorator is designed to be called once per process — it
    sets up global config state that can't be reset between tests.  Running it
    in a subprocess sidesteps that entirely and tests the real entry point.

    Why `++experiments.lightweight=true`?
    --------------------------------------
    The `++` prefix is a Hydra override syntax meaning "add this key if it
    doesn't already exist in the config, or override it if it does".  Without
    it, Hydra would throw an error if the key wasn't declared in the YAML.
    """
    run_dir = tmp_path / "TESTING_PRESET"
    repo_root = Path(__file__).resolve().parents[1]

    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=testing",

        # force a single Hydra run into pytest's temp directory
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",

        # 5 epochs is enough to check the pipeline runs without NaNs
        "training.num_epochs=5",
        "training.patience=100",
        "training.print_every=999999",

        # silence all output and external services
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
        "++experiments.lightweight=true",

        # turn local save on so we can inspect the .npz output
        "experiments.local_save.enabled=true",
    ]

    result = subprocess.run(
        cmd,
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, f"Pipeline failed:\n{result.stderr}"
    assert "✗ Run failed" not in result.stdout
    assert "✓ Run finished" in result.stdout

    # run_forecast.py writes one <preset>_<model>_results.npz per run
    result_files = list(run_dir.glob("*_results.npz"))
    assert len(result_files) == 1

    # load the saved arrays
    with np.load(result_files[0]) as npz:
        arrays = dict(npz)

    # scalar metrics must be finite and non-negative
    for key in ("train/mse", "forecast/mse", "train/rmse", "forecast/rmse"):
        assert key in arrays, f"Missing key '{key}' in results"
        val = float(arrays[key])
        assert np.isfinite(val), f"{key} = {val} is not finite"
        assert val >= 0.0,       f"{key} = {val} is negative"

    # prediction trajectory (only present in non-lightweight mode)
    if "preds_raw" in arrays:
        assert np.all(np.isfinite(arrays["preds_raw"])), "preds_raw contains non-finite values"


@pytest.mark.integration
def test_smoke_ude_interactions(tmp_path):
    """
    Smoke test: all 8 UDE interaction_level x interaction_type combinations complete without crashing.

    Runs smoke_ude_interactions.yaml in MULTIRUN mode (2 levels x 4 types = 8 jobs).
    Each job trains for 5 epochs — enough to catch instantiation and forward-pass
    bugs without waiting for convergence.
    """
    repo_root = Path(__file__).resolve().parents[1]

    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=smoke_ude_interactions",

        # redirect multirun output to pytest's tmp dir
        f"hydra.sweep.dir={tmp_path}/smoke_sweep",

        # tiny training
        "training.num_epochs=5",
        "training.patience=100",
        "training.print_every=999999",

        # silence external services (lightweight already set in preset)
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
    ]

    result = subprocess.run(
        cmd,
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, (
        f"Smoke sweep exited non-zero.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "✗ Run failed" not in result.stdout, (
        f"At least one interaction combination crashed:\n{result.stdout}"
    )
    n_finished = result.stdout.count("✓ Run finished")
    assert n_finished == 8, (
        f"Expected 8 successful runs, got {n_finished}.\nSTDOUT:\n{result.stdout}"
    )
