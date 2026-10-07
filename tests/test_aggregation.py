# tests
import numpy as np
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from src.utils.hydra_aggregator import scalar_or_nan, _select, _construction_columns


def test_scalar_or_nan_reads_scalar():
    arrays = {"forecast/rmse": np.array(0.25)}
    assert scalar_or_nan(arrays, "forecast/rmse") == 0.25


def test_scalar_or_nan_missing_key_returns_nan():
    arrays = {}
    assert np.isnan(scalar_or_nan(arrays, "missing"))


def test_scalar_or_nan_vector_returns_nan():
    arrays = {"train/loss": np.array([1.0, 0.5])}
    assert np.isnan(scalar_or_nan(arrays, "train/loss"))


def test_select_reads_nested_value():
    cfg = OmegaConf.create({"models": {"model": {"interaction_type": "multiplicative"}}})
    assert _select(cfg, "models.model.interaction_type") == "multiplicative"


def test_select_missing_value_returns_default():
    cfg = OmegaConf.create({"models": {"name": "mlp"}})
    assert _select(cfg, "models.model.interaction_type") == "none"


def test_construction_columns_for_a_named_construction():
    cfg = OmegaConf.create({"architecture": {"model": {"construction": "parameter_additive"}}})
    assert _construction_columns(cfg) == {
        "construction": "parameter_additive",
        "interaction_level": "parameter",
        "interaction_type": "additive",
    }


def test_construction_columns_for_a_run_saved_before_constructions():
    """Old runs carry the level and type fields directly and no construction."""
    cfg = OmegaConf.create({"architecture": {"model": {
        "interaction_level": "process", "interaction_type": "perturbative"}}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "process",
        "interaction_type": "perturbative",
    }


def test_construction_columns_for_a_pure_prior():
    cfg = OmegaConf.create({"architecture": {"model": {"construction": "none"}}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "none",
        "interaction_type": "none",
    }


def test_construction_columns_for_an_mlp():
    cfg = OmegaConf.create({"architecture": {"name": "mlp"}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "none",
        "interaction_type": "none",
    }
