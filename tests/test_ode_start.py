"""
Tests for ode_start: the start build_ode_init gives a run reaches the model through
build_model -> UDE (src/models/model_utils/ode_init.py, src/models/ude.py).

Tests:
    test_ode_start_reaches_model_config_unchanged - beta starts at ode_start's value, gamma at its
                                                    yaml value, and the config keeps the yaml value
    test_z0_start_reaches_model_config_unchanged  - the same for z0: E starts at z0_start's value,
                                                    I at its yaml value, the config keeps 33
"""
import os

import jax
import numpy as np
from hydra import compose, initialize_config_dir

# importing run_forecast registers the ${...} resolvers the configs use
import run_forecast  # noqa: F401
from src.data import load_preprocess, build_exp_data
from src.models.model_builder import build_model
from src.models.model_utils.ode_init import model_ode_start

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
KEY = jax.random.PRNGKey(0)


def test_ode_start_reaches_model_config_unchanged():
    """
    The start is passed in, never written into the config: the model starts from ode_start where
    it has an entry and from the yaml value elsewhere, and cfg still holds the yaml values
    (sir.yaml: beta 1.025, gamma 0.425).
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=process_perturbative", "priors=sir", "data=early_covid_no_scaling",
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))

    model = build_model(cfg, exp_data=exp_data, key=KEY, kinetic_start={"beta": 0.6})
    start = model_ode_start(model)

    # rtol: the model stores float32
    np.testing.assert_allclose(start["beta"], 0.6, rtol=1e-6)
    np.testing.assert_allclose(start["gamma"], 0.425, rtol=1e-6)
    assert cfg.priors.prior.beta.value == 1.025


def test_z0_start_reaches_model_config_unchanged():
    """
    The same for z0: z0_start (a job's z0 columns, e.g. {"E": 50.0}) reaches the built model's z0
    entries through build_model -> UDE -> BaseODE; an entry without one keeps its yaml value, and
    cfg still holds the yaml values (seir_z0_covid_de_wave1.yaml: E 33, I 33).

    random_init is switched off on E and I, as a multistart preset does: with random_init: true
    an entry draws its own start and the table value wouldn't be used.
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=process_perturbative", "priors=seir_z0_covid_de_wave1",
            "data=covid_counts_max",
            "priors.z0.E.random_init=false", "priors.z0.I.random_init=false",
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))

    model = build_model(cfg, exp_data=exp_data, key=KEY, z0_start={"E": 50.0})
    start = model_ode_start(model)

    # rtol: the model stores float32
    np.testing.assert_allclose(start["z0.E"], 50.0, rtol=1e-6)
    np.testing.assert_allclose(start["z0.I"], 33.0, rtol=1e-6)
    assert cfg.priors.z0.E.value == 33
