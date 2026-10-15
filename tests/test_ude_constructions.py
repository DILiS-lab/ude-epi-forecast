"""
Tests for the named UDE constructions (CONSTRUCTIONS in ude_consistency.py):
each name maps to the interaction level and type it stands for, and a name
that is not in the table is rejected. Architecture configs name their
construction, and a model built from them carries it.
"""
import os

import jax
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.model_utils.ude_consistency import (
    CONSTRUCTIONS,
    construction_factory,
    interaction_activation,
)

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
IDENTITY = "src.models.model_utils.ude_consistency.identity"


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


@pytest.mark.parametrize("name, activation", [
    ("process_perturbative",   IDENTITY),
    ("process_replacement",    "jax.nn.softplus"),
    ("parameter_perturbative", IDENTITY),
    ("parameter_additive",     "jax.nn.softplus"),
    ("derivative_additive",    IDENTITY),
])
def test_naming_the_construction_keeps_the_final_activation(name, activation):
    """Same final activation as when level and type were configured separately."""
    assert interaction_activation(name) == activation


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
