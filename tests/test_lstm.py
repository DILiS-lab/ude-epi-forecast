"""
LSTM baseline (src/models/baselines/lstm.py): teacher-forced one-step predictions for training,
autoregressive rollout for the forecast, softplus output, optional observation model.
"""
import dataclasses
from pathlib import Path
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.models.abstract_model import AbstractModel
from src.models.baselines.lstm import LSTM
from src.models.model_builder import build_model
from src.training.optimizers import param_group_labels
from src.training.training_utils import save_model
from src.utils.post_run_analysis import build_run_analysis

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
KEY = jax.random.PRNGKey(0)
# the deep-ensembles split: COVID Germany wave 1, train days 0-30, forecast days 31-99
OVERRIDES = ["architecture=lstm", "experiments=forecast", "data=covid_counts_max",
             "experiments.train_end=30", "experiments.horizon=69",
             "training.num_epochs=200", "training.print_every=0"]
NOISES = ["gaussian", "gaussian_hetero", "negative_binomial", "log_normal"]


def _setup(overrides=(), key=KEY):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=OVERRIDES + list(overrides))
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return cfg, exp_data, build_model(cfg, exp_data=exp_data, key=key)


@pytest.fixture(scope="module")
def built():
    return _setup()


def test_built_from_config(built):
    cfg, _, model = built
    assert isinstance(model, LSTM) and isinstance(model, AbstractModel)
    assert len(model.cells) == cfg.architecture.lstm.num_layers == 2
    assert model.hidden_size == cfg.architecture.lstm.hidden_size == 32
    assert model.cells[0].input_size == 2          # (previous y, time)
    assert model.noise is None
    # 2 stacked cells of 32 + readout
    n = sum(x.size for x in jax.tree.leaves(eqx.filter(model, eqx.is_array)))
    assert n == 4 * 32 * (2 + 32 + 1) + 4 * 32 * (32 + 32 + 1) + 33


def test_call_teacher_forcing(built):
    _, exp_data, model = built
    window = exp_data.training
    preds = model(model_input=window)
    assert preds.shape == window.y.shape
    assert preds[0] == window.y[0]                  # day 0: y_0, no residual
    assert jnp.all(preds[1:] > 0)                   # softplus

    # step t sees the observed y_{t-1}: changing the last observation changes no prediction
    changed = eqx.tree_at(lambda w: w.y, window, window.y.at[-1].set(123.0))
    assert jnp.array_equal(model(model_input=changed), preds)
    # ...while changing an earlier one changes the next day's
    changed = eqx.tree_at(lambda w: w.y, window, window.y.at[5].set(123.0))
    assert not jnp.allclose(model(model_input=changed)[6], preds[6])


def test_forecast_rollout(built):
    _, exp_data, model = built
    fc = model.forecast(exp_data)
    full, n_train = exp_data.full_window, exp_data.training.y.shape[0]
    assert fc.obs.shape == full.y.shape
    assert jnp.array_equal(fc.grid_ts, full.ts) and jnp.array_equal(fc.grid, fc.obs)
    # in sample: the same as training sees
    assert jnp.allclose(fc.obs[:n_train], model(model_input=exp_data.training))
    assert jnp.all(fc.obs[n_train:] > 0)

    # out of sample: the observations after the training window are never used
    later = eqx.tree_at(lambda w: w.y, full, full.y.at[n_train:].set(0.0))
    hidden = dataclasses.replace(exp_data, full_window=later)
    assert jnp.array_equal(model.forecast(hidden).obs, fc.obs)


def test_training_lowers_the_loss():
    cfg, exp_data, model = _setup()
    _, history = model.train(cfg, exp_data)
    assert len(history["train/loss"]) == 200
    assert history["train/loss"][-1] < 0.1 * history["train/loss"][0]


@pytest.mark.parametrize("noise", NOISES)
def test_observation_models(noise):
    cfg, exp_data, model = _setup([f"noise={noise}", "training.loss=obs_nll",
                                   "training.num_epochs=20"])
    assert model.noise is not None and model.noise.family == noise
    # the noise parameters get their own optimizer group, the network the default one
    labels = set(jax.tree.leaves(param_group_labels(eqx.filter(model, eqx.is_array))))
    assert labels == {"default", "noise"}
    trained, history = model.train(cfg, exp_data)
    assert np.all(np.isfinite(history["train/loss"]))
    analysis, _ = build_run_analysis(cfg=cfg, exp_data=exp_data, model=trained)
    assert analysis["noise_family"] == noise
    assert np.all(np.isfinite(analysis["preds_std_raw"]))


def test_save_and_reload(tmp_path, built):
    _, _, model = built
    save_model(model, tmp_path / "model.eqx")
    _, _, skeleton = _setup(key=jax.random.PRNGKey(1))       # other weights, same structure
    reloaded = eqx.tree_deserialise_leaves(tmp_path / "model.eqx", like=skeleton)
    for a, b in zip(jax.tree.leaves(eqx.filter(model, eqx.is_array)),
                    jax.tree.leaves(eqx.filter(reloaded, eqx.is_array)), strict=True):
        assert jnp.array_equal(a, b)
