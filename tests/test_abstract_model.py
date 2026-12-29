"""
AbstractModel (src/models/abstract_model.py): every BaseODE model is one, and its train / forecast
are exactly what the pipeline did before (train_orchestrator; solve -> prediction -> predict_obs).
"""
from pathlib import Path
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest
from hydra import compose, initialize_config_dir

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.models.abstract_model import AbstractModel, Forecast
from src.models.base_ode import BaseODE
from src.models.mlp import MlpNode
from src.models.model_builder import build_model
from src.models.ude import UDE
from src.training.train_orchestrator import train_orchestrator

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
KEY = jax.random.PRNGKey(0)

ARCHITECTURES = {
    "mlp": MlpNode,                      # NODE
    "process_perturbative": UDE,         # UDE (the default preset)
    "pure_prior": UDE,                   # prior only, no network
}


def _setup(overrides):
    """
    Returns:
        cfg, exp_data, model - config, data and model built with the given overrides
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=list(overrides))
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return cfg, exp_data, build_model(cfg, exp_data=exp_data, key=KEY)


def test_abstract_model_cannot_be_instantiated():
    with pytest.raises(TypeError):
        AbstractModel()  # pylint: disable=abstract-class-instantiated


@pytest.mark.parametrize("arch, cls", ARCHITECTURES.items())
def test_ode_models_are_abstract_models(arch, cls):
    _, _, model = _setup([f"architecture={arch}"])
    assert isinstance(model, cls)
    assert isinstance(model, BaseODE)
    assert isinstance(model, AbstractModel)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forecast_is_solve_prediction_predict_obs(arch):
    _, exp_data, model = _setup([f"architecture={arch}"])
    fc = model.forecast(exp_data)
    assert isinstance(fc, Forecast)

    full = exp_data.full_window
    sol = model.solve(model_input=full)
    grid = model.prediction(sol.ts, sol.ys)
    assert jnp.array_equal(fc.grid_ts, sol.ts)
    assert jnp.array_equal(fc.grid, grid)
    assert jnp.array_equal(fc.obs, model.predict_obs(grid, full))
    # the observation-day part is what training sees: the model called on the full window
    assert jnp.allclose(fc.obs, model(model_input=full))
    assert fc.obs.shape == full.y.shape


def test_train_is_train_orchestrator():
    cfg, exp_data, model = _setup(["training=minimal_debug"])
    trained, history = model.train(cfg, exp_data)
    ref, ref_history = train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)

    assert isinstance(trained, type(model))
    assert history.keys() == ref_history.keys()
    assert history["train/loss"] == ref_history["train/loss"]
    leaves = jax.tree.leaves(eqx.filter(trained, eqx.is_array))
    ref_leaves = jax.tree.leaves(eqx.filter(ref, eqx.is_array))
    assert all(jnp.array_equal(a, b) for a, b in zip(leaves, ref_leaves, strict=True))
