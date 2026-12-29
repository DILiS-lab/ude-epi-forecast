## test full pipeline works
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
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
        "uv", "run", "python", "main.py",

        # Use the real basic preset.
        "presets=basic_run",

        # Force a single Hydra run into pytest's temp directory.
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",

        # Make training tiny; a training-table row every 5 epochs (run_report.txt)
        "training.num_epochs=10",
        "training.print_every=5",

        # Make the run silent.
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",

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

    # The training table: one row per 5 epochs (0, 5), the live table's columns but Elapsed
    lines = (run_dir / "run_report.txt").read_text().splitlines()
    header = next(line for line in lines if line.strip().startswith("Epoch"))
    columns = [c.strip() for c in header.split("|")]
    assert columns[:2] == ["Epoch", "MSE"]
    assert "RMSE" not in columns
    assert "Elapsed" not in columns
    # basic_run: SEIR, so z0 per compartment in data units
    assert columns[-4:] == ["S0", "E0", "I0", "R0"]
    rows = [line.split("|") for line in lines
            if "|" in line and line.split("|")[0].strip().isdigit()]
    assert [int(r[0]) for r in rows] == [0, 5]
    assert all(len(r) == len(columns) for r in rows)

    # Hydra log should exist
    assert (run_dir / "run.log").exists()

    # At least one saved .npz result should exist
    result_files = list(run_dir.glob("*_results.npz"))
    assert len(result_files) == 1

    # The trained model is saved (and no half-written .tmp is left)
    assert (run_dir / "model.eqx").exists()
    assert not list(run_dir.glob("*.tmp"))


@pytest.mark.integration
def test_testing_preset_outputs_finite_values(tmp_path):
    """
    Runs the full pipeline using configs/presets/testing.yaml and checks
    that the saved results contain finite, non-negative metrics.

    How this works
    --------------
    pytest's `tmp_path` fixture gives us a fresh temporary directory for each
    test run.  We launch main.py as a subprocess (the same way you
    would from the terminal), passing Hydra overrides as command-line
    arguments to keep the run tiny and silent.  After it finishes we load the
    saved .npz file and inspect the arrays directly.

    Why subprocess?
    ---------------
    Hydra's @main decorator is designed to be called once per process — it
    sets up global config state that can't be reset between tests.  Running it
    in a subprocess sidesteps that entirely and tests the real entry point.
    """
    run_dir = tmp_path / "TESTING_PRESET"
    repo_root = Path(__file__).resolve().parents[1]

    cmd = [
        "uv", "run", "python", "main.py",
        "presets=testing",

        # force a single Hydra run into pytest's temp directory
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",

        # 5 epochs is enough to check the pipeline runs without NaNs
        "training.num_epochs=5",
        "training.print_every=999999",

        # silence all output and external services
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",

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

    # main.py writes one <preset>_<model>_results.npz per run
    result_files = list(run_dir.glob("*_results.npz"))
    assert len(result_files) == 1

    # load the saved arrays
    with np.load(result_files[0]) as npz:
        arrays = dict(npz)

    # scalar metrics must be finite and non-negative
    for key in ("train/mse", "forecast/mse"):
        assert key in arrays, f"Missing key '{key}' in results"
        val = float(arrays[key])
        assert np.isfinite(val), f"{key} = {val} is not finite"
        assert val >= 0.0,       f"{key} = {val} is negative"

    # prediction trajectory is always saved
    assert "preds_raw" in arrays, "preds_raw missing from results"
    assert np.all(np.isfinite(arrays["preds_raw"])), "preds_raw contains non-finite values"


@pytest.mark.integration
def test_smoke_ude_interactions(tmp_path):
    """
    Smoke test: every named UDE construction completes without crashing.

    Runs smoke_ude_interactions.yaml in MULTIRUN mode (5 constructions = 5 jobs).
    Each job trains for 5 epochs — enough to catch instantiation and forward-pass
    bugs without waiting for convergence.
    """
    repo_root = Path(__file__).resolve().parents[1]

    cmd = [
        "uv", "run", "python", "main.py",
        "presets=smoke_ude_interactions",

        # redirect multirun output to pytest's tmp dir
        f"hydra.sweep.dir={tmp_path}/smoke_sweep",

        # tiny training
        "training.num_epochs=5",
        "training.print_every=999999",

        # silence external services
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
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
    assert n_finished == 5, (
        f"Expected 5 successful runs, got {n_finished}.\nSTDOUT:\n{result.stdout}"
    )


@pytest.mark.integration
def test_multirun_with_a_failing_job_is_aggregated(tmp_path):
    """
    A 2-job multirun where job 1's data file is missing: the sweep still finishes, the callback
    aggregates it, the completed job has its run_summary.csv and is the one row of
    sweep_summary.csv, and sweep_status.csv lists both jobs with their status.
    """
    sweep_dir = tmp_path / "SWEEP"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        "uv", "run", "python", "main.py", "-m",
        "presets=testing",
        "data=covid_counts_max",
        "data.path=data/covid/small_covid_data.csv,data/does_not_exist.csv",
        f"hydra.sweep.dir={sweep_dir}",
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
    ]
    result = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, check=False)

    assert result.returncode == 0
    assert "Aggregation failed" not in result.stdout

    aggregates = list(sweep_dir.glob("aggregate_*"))
    assert len(aggregates) == 1
    status = pd.read_csv(aggregates[0] / "sweep_status.csv").sort_values("run_num")
    assert list(status["status"]) == ["completed", "failed"]
    assert len(pd.read_csv(aggregates[0] / "sweep_summary.csv")) == 1
    assert (sweep_dir / "0" / "run_summary.csv").exists()
