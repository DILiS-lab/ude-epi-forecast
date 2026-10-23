"""
Tests for the ode_init config group (configs/ode_init/).

Only composes configs, no training. Checks what the rest of the code relies on:
the default, that each option's method names its file (build_ode_init chooses by method),
and that a single-run option stays one run.

Tests:
    test_default_is_fixed_initial_value       - a plain run starts from the yaml values
    test_method_matches_option_name           - method == the option's file name, for every option
    test_single_run_options_do_not_sweep      - no MULTIRUN, no row sweep

NOTE: @pytest.mark.parametrize(...) means run the following tests for each entry of (...)
"""
import os

import pytest
from hydra import compose, initialize_config_dir

# importing run_forecast registers the ${...} resolvers the configs use
import run_forecast  # noqa: F401

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))

SINGLE_RUN_OPTIONS = ["fixed_initial_value"]


def _compose(overrides=()):
    """
    The full config, including the hydra node (mode, sweeper params, runtime choices).

    Returns:
        cfg - composed DictConfig, as run_forecast.py would see it plus cfg.hydra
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


@pytest.mark.parametrize("option", SINGLE_RUN_OPTIONS)
def test_method_matches_option_name(option):
    """
    build_ode_init chooses what to do by ode_init.method. A method that differs from the
    file name would match none of its cases.
    """
    cfg = _compose([f"ode_init={option}"])
    # the chosen file, as Hydra records it
    assert cfg.hydra.runtime.choices.ode_init == option
    assert cfg.ode_init.method == option


@pytest.mark.parametrize("option", SINGLE_RUN_OPTIONS)
def test_single_run_options_do_not_sweep(option):
    """
    The single-run options stay one run: no MULTIRUN and no row sweep.
    """
    cfg = _compose([f"ode_init={option}"])
    assert str(cfg.hydra.mode) != "RunMode.MULTIRUN"
    assert "ode_init.row" not in (cfg.hydra.sweeper.params or {})
