"""
Tests for the named UDE constructions (CONSTRUCTIONS in ude_consistency.py):
each name maps to the interaction level and type it stands for, and a name
that is not in the table is rejected. Architecture configs name their
construction, and a model built from them carries it. Each construction's link
gives the formula it stands for.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.ude import UDE
from src.models.model_utils.ude_consistency import (
    CONSTRUCTIONS,
    LINKS,
    construction_factory,
)

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


def _build_sir_model(architecture: str, overrides=()):
    """SIR model built from an architecture config, as run_forecast.py builds it."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            f"architecture={architecture}", "priors=sir", "data=early_covid_no_scaling",
            *overrides,
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return instantiate(cfg.architecture.model, _partial_=True)(
        key=jax.random.PRNGKey(0),
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )


@pytest.mark.parametrize("name, level, itype", [
    ("process_perturbative",   "process",   "perturbative"),
    ("process_replacement",    "process",   "replacement"),
    ("parameter_perturbative", "parameter", "perturbative"),
    ("parameter_additive",     "parameter", "additive"),
    ("derivative_additive",    "deriv",     "additive"),
])
def test_construction_names_map_to_their_level_and_type(name, level, itype):
    assert construction_factory(name) == (level, itype)


def test_none_is_a_pure_prior_with_no_interaction_type():
    _, itype = construction_factory("none")
    assert itype is None


def test_names_are_case_insensitive():
    assert construction_factory("Process_Perturbative") == CONSTRUCTIONS["process_perturbative"]


@pytest.mark.parametrize("name", ["gating", "process_gating", "derivative_perturbative",
                                  "derivative_replacement", "parameter_replacement"])
def test_unnamed_pairings_are_rejected(name):
    with pytest.raises(ValueError, match="Unknown construction"):
        construction_factory(name)


def _interaction(construction, x, u, alpha=1.0):
    """UDE.interaction on one corrected object x with network output u, for a
    construction (built directly: interaction() only reads these fields)."""
    _, itype = CONSTRUCTIONS[construction]
    link, link_inv = LINKS[construction]
    ude = object.__new__(UDE)
    for name, val in [("active_idx", (0,)), ("active_alpha", (alpha,)),
                      ("interaction_type", itype), ("link", link), ("link_inv", link_inv)]:
        object.__setattr__(ude, name, val)
    return float(ude.interaction(jnp.array([x]), (jnp.asarray(u),))[0])


def _softplus(x):
    return np.log1p(np.exp(x))


def test_every_construction_has_a_link():
    assert set(LINKS) == set(CONSTRUCTIONS)


@pytest.mark.parametrize("construction, x, u, expected", [
    # perturbative: x * exp(u), positive even where x * (1 + u) was negative
    ("process_perturbative",   0.5, -1.5, 0.5 * np.exp(-1.5)),
    ("parameter_perturbative", 0.5, -1.5, 0.5 * np.exp(-1.5)),
    # additive: added where x is unconstrained, so it can lower x and stays positive
    ("parameter_additive",     0.5, -3.0, _softplus(np.log(np.expm1(0.5)) - 3.0)),
    ("derivative_additive",   -0.3,  0.4, 0.1),
    # replacement: softplus(u), x discarded
    ("process_replacement",    0.5, -2.0, _softplus(-2.0)),
])
def test_link_gives_the_construction_formula(construction, x, u, expected):
    assert np.isclose(_interaction(construction, x, u), expected, rtol=1e-6)


@pytest.mark.parametrize("construction", [
    "process_perturbative", "parameter_perturbative", "parameter_additive", "derivative_additive",
])
def test_zero_network_output_recovers_the_prior(construction):
    """Corrective constructions give the uncorrected value back at u = 0
    (replacement discards it, so it is excluded)."""
    assert np.isclose(_interaction(construction, 0.5, 0.0), 0.5, rtol=1e-6)


@pytest.mark.parametrize("architecture, construction, level, itype", [
    ("process_perturbative",   "process_perturbative",   "process",   "perturbative"),
    ("process_replacement",    "process_replacement",    "process",   "replacement"),
    ("parameter_perturbative", "parameter_perturbative", "parameter", "perturbative"),
    ("parameter_additive",     "parameter_additive",     "parameter", "additive"),
    ("derivative_additive",    "derivative_additive",    "deriv",     "additive"),
    ("pure_prior",             "none",                   "process",   None),
])
def test_architecture_builds_with_its_construction(architecture, construction, level, itype):
    model = _build_sir_model(architecture)
    assert (model.construction, model.interaction_level, model.interaction_type) == \
        (construction, level, itype)


def test_unknown_construction_fails_when_the_model_is_built():
    with pytest.raises(Exception, match="Unknown construction"):
        _build_sir_model("process_perturbative",
                         overrides=["architecture.model.construction=process_gating"])
