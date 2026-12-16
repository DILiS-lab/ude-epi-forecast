"""
Tests for the ode_init config group (configs/ode_init/).

Only composes configs, no training. Checks what the rest of the code relies on:
the default, that each option's method names its file (main.py and the
start-table callback choose by method), and that only the multistart options
launch one job per start.

Tests:
    test_default_is_fixed_initial_value       - a plain run starts from the yaml values
    test_method_matches_option_name           - method == the option's file name, for every option
    test_multistart_sweeps_one_job_per_start  - MULTIRUN, row swept over range(0, n_starts)
    test_single_run_options_do_not_sweep      - no MULTIRUN, no row sweep
    test_only_table_multistarts_write_a_table - the start-table callback, not for multistart_seeds

NOTE: @pytest.mark.parametrize(...) means run the following tests for each entry of (...)
"""
import os

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))

SINGLE_RUN_OPTIONS = ["fixed_initial_value"]
TABLE_OPTIONS = ["multistart_random", "multistart_latin_hyper_cube"]
MULTISTART_OPTIONS = TABLE_OPTIONS + ["multistart_seeds"]


def _compose(overrides=()):
    """
    The full config, including the hydra node (mode, sweeper params, runtime choices).

    Returns:
        cfg - composed DictConfig, as main.py would see it plus cfg.hydra
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=list(overrides), return_hydra_config=True)


def test_default_is_fixed_initial_value():
    """
    Without an ode_init override a run starts from the yaml values, as before the group
    existed. A missing default would leave cfg.ode_init undefined in every run.
    """
    cfg = _compose()
    assert cfg.ode_init.method == "fixed_initial_value"


@pytest.mark.parametrize("option", SINGLE_RUN_OPTIONS + MULTISTART_OPTIONS)
def test_method_matches_option_name(option):
    """
    main.py and the start-table callback choose what to do by ode_init.method.
    A method that differs from the file name (e.g. a sampler's function name) would match
    none of their cases.
    """
    cfg = _compose([f"ode_init={option}"])
    # the chosen file, as Hydra records it
    assert cfg.hydra.runtime.choices.ode_init == option
    assert cfg.ode_init.method == option


@pytest.mark.parametrize("option", MULTISTART_OPTIONS)
@pytest.mark.parametrize("n_starts", [None, 7])   # None: the yaml's own n_starts
def test_multistart_sweeps_one_job_per_start(option, n_starts):
    """
    A multistart option turns the run into a multirun with one job per start: row is swept
    over range(0, n_starts), and follows n_starts when it is overridden.
    """
    overrides = [f"ode_init={option}"]
    if n_starts is not None:
        overrides.append(f"ode_init.n_starts={n_starts}")
    cfg = _compose(overrides)

    expected_n = cfg.ode_init.n_starts
    assert str(cfg.hydra.mode) == "RunMode.MULTIRUN"
    # remove spaces so "range(0, 4)" and "range(0,4)" compare equal;
    # the sweep steps by ode_init.rows_per_job, 1 by default: one job per start
    row_sweep = str(cfg.hydra.sweeper.params["ode_init.row"]).replace(" ", "")
    assert row_sweep == f"range(0,{expected_n},{cfg.ode_init.rows_per_job})"
    assert cfg.ode_init.rows_per_job == 1 and cfg.ode_init.workers == 1


@pytest.mark.parametrize("option", MULTISTART_OPTIONS)
def test_multistart_rows_per_job_steps_the_sweep(option):
    """rows_per_job > 1: one job per block of rows, each job starting at its first row."""
    cfg = _compose([f"ode_init={option}", "ode_init.n_starts=10", "ode_init.rows_per_job=4"])
    row_sweep = str(cfg.hydra.sweeper.params["ode_init.row"]).replace(" ", "")
    assert row_sweep == "range(0,10,4)"
    # the job folder follows rows_per_job (resolver tested in test_chunked_runs.py)
    assert "multistart_subdir" in OmegaConf.to_yaml(cfg.hydra.sweep, resolve=False)


@pytest.mark.parametrize("option", SINGLE_RUN_OPTIONS)
def test_single_run_options_do_not_sweep(option):
    """
    The single-run options stay one run: no MULTIRUN and no row sweep.
    """
    cfg = _compose([f"ode_init={option}"])
    assert str(cfg.hydra.mode) != "RunMode.MULTIRUN"
    assert "ode_init.row" not in (cfg.hydra.sweeper.params or {})


@pytest.mark.parametrize("option", MULTISTART_OPTIONS)
def test_only_table_multistarts_write_a_table(option):
    """
    The table options register the callback that writes ode_init_<prior>.csv before the jobs;
    multistart_seeds has no table (its rows differ only in their key), so no callback.
    """
    cfg = _compose([f"ode_init={option}"])
    callbacks = cfg.hydra.callbacks or {}
    assert ("ode_init_table" in callbacks) == (option in TABLE_OPTIONS)
