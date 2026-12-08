"""
Unit tests for src/utils/hydra_callbacks.py

WriteOdeInitTable.on_multirun_start is called directly, the way Hydra calls it before a
multistart's jobs, on a small config built here (no Hydra run, no training). The sweep folder is
pytest's tmp_path.

Tests:
    test_writes_one_column_per_kinetic_parameter - csv: every kinetic parameter, sampled or not
    test_csv_values_match_json_u                 - the json's u gives back the csv's values
    test_same_ode_init_seed_same_table           - same seed same table, another seed another one
    test_no_samplable_parameter_raises           - a multistart with nothing to sample stops
    test_unknown_method_raises                   - a method the callback doesn't know stops
    test_slurm_aggregation_command               - sbatch command: launcher's partition and
                                                   account, the sweep's Python, the right
                                                   aggregator, the callback's aggregate folder
    test_slurm_sweep_submits_its_aggregation     - with the Slurm launcher on_multirun_end submits a
                                                   job and doesn't aggregate itself; if sbatch
                                                   fails it aggregates in place

NOTE: @pytest.mark.parametrize(...) means run the following tests for each entry of (...)
"""
import json
import sys

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

# local
from src.models.model_utils.initialisation_samplers import KINETIC_PARAMETER_TARGET
from src.models.model_utils.probability_distributions import LogUniform, Uniform
from src.utils import hydra_callbacks
from src.utils.hydra_callbacks import WriteOdeInitTable

N_STARTS = 5
PRIOR_NAME = "toy"   # stands in for hydra.runtime.choices.priors


def _prior():
    """
    A small prior block, one kinetic parameter of each kind, in this yaml order:
        beta  - trainable, start_dist         -> sampled
        rho   - trainable, no start_dist      -> starts at value
        gamma - trainable, start_dist         -> sampled
        sigma - not trainable, has start_dist -> sampled
    """
    return {
        "_target_": "src.priors.seir.PriorSeir",
        "_recursive_": False,
        "beta": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 2.0,
                 "value": 0.3, "trainable": True,
                 "start_dist": {"dist_type": "log_uniform", "min_value": 0.15, "max_value": 1.5}},
        "rho": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.01, "upper": 1.0,
                "value": 0.5, "trainable": True},
        "gamma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 0.8,
                  "value": 0.14, "trainable": True,
                  "start_dist": {"dist_type": "uniform", "min_value": 0.1, "max_value": 0.25}},
        "sigma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.02, "upper": 1.0,
                  "value": 0.2, "trainable": False,
                  "start_dist": {"dist_type": "log_uniform", "min_value": 0.17, "max_value": 0.45}},
    }


def _config(sweep_dir, *, method="multistart_random", ode_init_seed=0, prior=None):
    """
    The parts of C0 (the multirun's config) the callback reads.

    Returns:
        config - DictConfig with hydra.sweep.dir, hydra.runtime.choices.priors, priors.prior, ode_init
    """
    return OmegaConf.create({
        "hydra": {"sweep": {"dir": str(sweep_dir)},
                  "runtime": {"choices": {"priors": PRIOR_NAME}}},
        "priors": {"prior": _prior() if prior is None else prior},
        "ode_init": {"method": method, "n_starts": N_STARTS, "ode_init_seed": ode_init_seed,
                     "row": 0},
    })


def _read_csv(sweep_dir):
    """The table the callback wrote, indexed by row."""
    return pd.read_csv(sweep_dir / f"ode_init_{PRIOR_NAME}.csv", index_col="row")


@pytest.mark.parametrize("method", ["multistart_latin_hyper_cube", "multistart_random"])
def test_writes_one_column_per_kinetic_parameter(tmp_path, method):
    """
    The csv is the record of every run's start: one row per run, one column per kinetic
    parameter in yaml order, sampled or not. Sampled columns lie inside their start_dist range;
    every other parameter repeats its value in every row.
    """
    WriteOdeInitTable().on_multirun_start(_config(tmp_path, method=method))
    table = _read_csv(tmp_path)

    assert list(table.columns) == ["beta", "rho", "gamma", "sigma"]
    assert len(table) == N_STARTS

    # sampled: inside the start_dist range
    assert table["beta"].between(0.15, 1.5).all()
    assert table["gamma"].between(0.1, 0.25).all()
    assert table["sigma"].between(0.17, 0.45).all()   # not trainable, still drawn
    # not sampled: the value, the same in every row
    assert (table["rho"] == 0.5).all()


def test_csv_values_match_json_u(tmp_path):
    """
    The two files describe the same table: each sampled parameter's u in the json, through its
    start_dist's from_unit, gives back the csv column. So the json is enough to rebuild the csv.
    """
    WriteOdeInitTable().on_multirun_start(_config(tmp_path))
    table = _read_csv(tmp_path)
    with open(tmp_path / f"ode_init_{PRIOR_NAME}.json", encoding="utf-8") as f:
        info = json.load(f)

    dists = {"beta": LogUniform(min_value=0.15, max_value=1.5),
             "gamma": Uniform(min_value=0.1, max_value=0.25),
             "sigma": LogUniform(min_value=0.17, max_value=0.45)}
    for name, dist in dists.items():
        values = np.asarray(dist.from_unit(np.asarray(info["u"][name])))
        # rtol: the csv stores float32 values as text
        np.testing.assert_allclose(table[name].to_numpy(), values, rtol=1e-6)


def test_same_ode_init_seed_same_table(tmp_path):
    """
    ode_init_seed fixes the whole table: writing it again with the same seed gives the same csv,
    value for value (rerunning one start rewrites the table); another seed gives another table.
    """
    first, again, other = tmp_path / "first", tmp_path / "again", tmp_path / "other"
    WriteOdeInitTable().on_multirun_start(_config(first, ode_init_seed=3))
    WriteOdeInitTable().on_multirun_start(_config(again, ode_init_seed=3))
    WriteOdeInitTable().on_multirun_start(_config(other, ode_init_seed=4))

    pd.testing.assert_frame_equal(_read_csv(first), _read_csv(again))
    assert not _read_csv(first).equals(_read_csv(other))


def test_no_samplable_parameter_raises(tmp_path):
    """
    A multistart with no samplable parameter would run the same start n_starts times;
    it stops before any job. Hydra only warns about a callback's exceptions, so the callback
    turns the error into SystemExit, which stops the multirun.
    """
    # only rho, the one parameter without a start_dist
    prior = {name: block for name, block in _prior().items()
             if name not in ("beta", "gamma", "sigma")}
    with pytest.raises(SystemExit, match="samplable"):
        WriteOdeInitTable().on_multirun_start(_config(tmp_path, prior=prior))


def test_unknown_method_raises(tmp_path):
    """
    The callback picks the sampler by method; a method it doesn't know stops the multirun
    (SystemExit) instead of writing a table from the wrong sampler.
    """
    with pytest.raises(SystemExit, match="Unknown"):
        WriteOdeInitTable().on_multirun_start(_config(tmp_path, method="multistart_sobol"))



def _slurm_config(tmp_path, task=("experiments.train_end=15,29",)):
    """The parts of a Slurm multirun's config the aggregation callback reads."""
    return OmegaConf.create({"hydra": {
        "sweep": {"dir": str(tmp_path)},
        "sweeper": {"params": None},
        "overrides": {"task": list(task)},
        "launcher": {
            "_target_": "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher",
            "partition": "small",
            "additional_parameters": {"account": "dilis"},
        },
    }})


def test_slurm_aggregation_command(tmp_path):
    """
    The job aggregates on a compute node with the launcher's partition and account, the Python
    that launched the sweep, the aggregator the sweep needs, and into the callback's folder.
    """
    out_dir = tmp_path / "aggregate_x"
    command = hydra_callbacks.slurm_aggregation_command(
        _slurm_config(tmp_path), tmp_path, out_dir, "horizon")

    assert command[0] == "sbatch"
    assert "--partition=small" in command and "--account=dilis" in command
    assert f"--output={tmp_path / 'aggregate_%j.log'}" in command
    job = command[command.index("--wrap") + 1]
    assert f"{sys.executable} -m src.utils.hydra_aggregator {tmp_path}" in job
    assert "--aggregator horizon" in job and f"--out-dir {out_dir}" in job


def test_slurm_sweep_submits_its_aggregation(tmp_path, monkeypatch, capsys):
    """
    With the Slurm launcher, on_multirun_end submits the aggregation and does not aggregate
    itself (this process is on the login node). If sbatch fails it aggregates in place, so the
    sweep is never left unaggregated.
    """
    aggregated = []
    monkeypatch.setattr(hydra_callbacks, "horizon_aggregator",
                        lambda multirun_dir, out_dir: aggregated.append("horizon"))
    monkeypatch.setattr(hydra_callbacks, "print_multirun_end", lambda result, t_start: None)

    class Done:
        stdout = "130700\n"

    monkeypatch.setattr(hydra_callbacks.subprocess, "run", lambda *a, **k: Done())
    hydra_callbacks.AutomatedMultirunAggregator().on_multirun_end(_slurm_config(tmp_path))
    assert aggregated == []
    assert "submitted to Slurm as job 130700" in capsys.readouterr().out

    def refused(*a, **k):
        raise hydra_callbacks.subprocess.CalledProcessError(1, "sbatch", stderr="invalid account")

    monkeypatch.setattr(hydra_callbacks.subprocess, "run", refused)
    hydra_callbacks.AutomatedMultirunAggregator().on_multirun_end(_slurm_config(tmp_path))
    assert aggregated == ["horizon"]
    assert "invalid account" in capsys.readouterr().out
