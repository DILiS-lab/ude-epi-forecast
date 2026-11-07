"""
Full pipeline test for the multistarts (random and Latin hypercube).

    multistart on SIR -> the callback writes ode_init_sir.csv -> every job trains 1 epoch
    -> each job's model started from its row of the table

Runs run_forecast.py for real (subprocess, as tests/test_full_pipeline.py does): a 2-start
multirun into pytest's tmp_path. The model's start is what the built model holds before training,
recorded in each job's run_info.json under "start"; comparing it with the table checks the whole
chain (table -> build_ode_init -> build_model -> UDE prior), not the table against itself.

Slow (a real run per job): marked integration, so `pytest -m "not integration"` skips it.

Tests:
    test_lhs_jobs_start_from_their_table_rows - every job's model starts from its table row
    test_z0_multistart_jobs_start_from_their_table_rows - the same with z0 entries in the table
                                                          (lhs_seir_covid: E, I drawn, R fixed)
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
N_STARTS = 2


def _job_row(job_dir: Path) -> int:
    """The ode_init.row the sweep gave this job, from its saved overrides."""
    # Hydra saves a job's config files in hydra.output_subdir: hydra_config in configs/config.yaml
    overrides = yaml.safe_load((job_dir / "hydra_config" / "overrides.yaml").read_text())
    rows = [o.split("=", 1)[1] for o in overrides if o.startswith("ode_init.row=")]
    assert len(rows) == 1, f"no single ode_init.row override in {job_dir}: {overrides}"
    return int(rows[0])


@pytest.mark.integration
@pytest.mark.parametrize("method", ["multistart_random", "multistart_latin_hyper_cube"])
def test_lhs_jobs_start_from_their_table_rows(tmp_path, method):
    """
    The table is the record of every run's start, so each job's model must start from exactly
    its row: beta and gamma before the first epoch equal row ode_init.row of ode_init_sir.csv.
    """
    sweep_dir = tmp_path / "LHS_PIPELINE_TEST"
    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=basic_run",
        "priors=sir",
        # sir.yaml has no start_dist; give beta and gamma one, inside their bounds
        "+priors.prior.beta.start_dist={dist_type:log_uniform,min_value:0.15,max_value:1.5}",
        "+priors.prior.gamma.start_dist={dist_type:log_uniform,min_value:0.1,max_value:0.25}",

        # the multistart: a multirun with one job per row, the table written before the jobs
        f"ode_init={method}",
        f"ode_init.n_starts={N_STARTS}",
        f"hydra.sweep.dir={sweep_dir}",

        # tiny training
        "training.num_epochs=1",
        "training.patience=100",
        "training.print_every=999999",

        # silent
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr[-3000:]

    # the callback's table: row, then beta, gamma
    table = pd.read_csv(sweep_dir / "ode_init_sir.csv", index_col="row")
    assert len(table) == N_STARTS

    # Hydra puts job k in sweep_dir/k
    job_dirs = sorted(p for p in sweep_dir.iterdir() if p.is_dir() and p.name.isdigit())
    assert len(job_dirs) == N_STARTS

    for job_dir in job_dirs:
        row = _job_row(job_dir)
        run_info = json.loads((job_dir / "run_info.json").read_text())
        assert "start" in run_info, (
            "run_info.json has no 'start': the model's kinetic parameters before training "
            "aren't recorded yet (needs build_ode_init + ode_start through build_model)"
        )
        start = run_info["start"]
        for name in table.columns:
            # rtol: float32 in the model, float32 written to the csv as text
            np.testing.assert_allclose(start[name], table.loc[row, name], rtol=1e-5,
                                       err_msg=f"{job_dir.name}: {name} did not start from row {row}")


@pytest.mark.integration
def test_z0_multistart_jobs_start_from_their_table_rows(tmp_path):
    """
    The same with z0 in the table (presets=lhs_seir_covid: beta, gamma, sigma, E, I drawn by the
    hypercube, R fixed at 0, S by mass conservation): the table has z0.E, z0.I, z0.R columns, and
    each job's model starts from its row, kinetic parameters and z0 entries alike
    (table -> build_ode_init -> build_model -> UDE prior and BaseODE z0).
    """
    sweep_dir = tmp_path / "LHS_Z0_PIPELINE_TEST"
    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=lhs_seir_covid",
        f"ode_init.n_starts={N_STARTS}",
        f"hydra.sweep.dir={sweep_dir}",

        # tiny training
        "training.num_epochs=1",
        "training.patience=100",
        "training.print_every=999999",

        # silent
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr[-3000:]

    table = pd.read_csv(sweep_dir / "ode_init_seir_z0_covid_de_wave1.csv", index_col="row")
    assert list(table.columns) == ["beta", "gamma", "sigma", "z0.E", "z0.I", "z0.R"]
    # the hypercube really varies E and I; R stays at its value
    assert table["z0.E"].nunique() == N_STARTS and table["z0.I"].nunique() == N_STARTS
    assert (table["z0.R"] == 0.0).all()

    job_dirs = sorted(p for p in sweep_dir.iterdir() if p.is_dir() and p.name.isdigit())
    assert len(job_dirs) == N_STARTS

    for job_dir in job_dirs:
        row = _job_row(job_dir)
        start = json.loads((job_dir / "run_info.json").read_text())["start"]
        for name in table.columns:
            # rtol: float32 in the model, float32 written to the csv as text
            np.testing.assert_allclose(start[name], table.loc[row, name], rtol=1e-5,
                                       err_msg=f"{job_dir.name}: {name} did not start from row {row}")
