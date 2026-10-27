"""
Wastewater observation map (PredictShedding) and the ww_infA preset.

PredictShedding observes the shedding compartments times one learnable shedding rate,
y = rho * sum(z[idx]), e.g. rho * (E + I) for SEIRS. rho is stored as log_rho, so it
stays positive and must be a trainable leaf of the model; if it were static, training
would silently keep rho at rho_init.

The model tests build the ww_infA model the way run_forecast.py does and compare the
prediction with rho * (E + I) read off the solved trajectory, so they do not depend on
training.
"""
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import ListConfig

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.model_utils.prediction_maps import PredictShedding

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))

# T = 3 time points of (S, E, I, R), people
ZS = jnp.array([
    [1000.0, 10.0, 5.0, 0.0],
    [ 990.0, 15.0, 9.0, 1.0],
    [ 975.0, 20.0, 15.0, 5.0],
])


def test_shedding_is_rho_times_shedding_compartments():
    predictor = PredictShedding(idx=[1, 2], rho_init=300.0)

    predicted = predictor(None, ZS, None)

    np.testing.assert_allclose(predicted, 300.0 * (ZS[:, 1] + ZS[:, 2]), rtol=1e-6)


def test_rho_is_stored_in_log_space():
    predictor = PredictShedding(idx=[1, 2], rho_init=300.0)

    np.testing.assert_allclose(predictor.log_rho, np.log(300.0), rtol=1e-6)
    np.testing.assert_allclose(predictor.rho, 300.0, rtol=1e-6)


def test_idx_from_hydra_listconfig_is_a_tuple_of_ints():
    # hydra passes idx as a ListConfig; it is a static field, so it must be hashable
    predictor = PredictShedding(idx=ListConfig([1, 2]), rho_init=1.0)

    assert predictor.idx == (1, 2)
    assert all(type(i) is int for i in predictor.idx)


def build_ww_model():
    """ww_infA model as run_forecast.py builds it."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=["presets=ww_infA"])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = instantiate(cfg.architecture.model, _partial_=True)(
        key=jax.random.PRNGKey(0),
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )
    return model, exp_data


def test_ww_preset_uses_shedding_on_E_and_I():
    model, _ = build_ww_model()

    assert isinstance(model.predictor, PredictShedding)
    assert model.predictor.idx == (1, 2)   # E, I in (S, E, I, R)


def test_ww_prediction_is_rho_times_E_plus_I():
    model, exp_data = build_ww_model()
    assert model.transform is None   # sol.ys is then the physical state

    sol = model.solve(model_input=exp_data.training)
    predicted = model.prediction(sol.ts, sol.ys)
    expected = model.predictor.rho * (sol.ys[:, 1] + sol.ys[:, 2])

    np.testing.assert_allclose(predicted, expected, rtol=1e-6)
    assert np.all(np.isfinite(predicted))
    assert np.all(predicted > 0.0)


def test_ww_rho_is_trainable():
    # the optimiser updates eqx.filter(model, eqx.is_inexact_array); log_rho must be in it
    model, _ = build_ww_model()

    trainable = eqx.filter(model, eqx.is_inexact_array)

    assert trainable.predictor.log_rho is not None


def test_ww_z0_sums_to_population():
    # mass_conservation_on_s0: (S0, E0, I0, R0) is a softmax split of N
    model, exp_data = build_ww_model()

    z0 = np.asarray(model.z0)

    assert z0.shape == (4,)
    assert np.all(z0 > 0.0)
    np.testing.assert_allclose(np.sum(z0), float(exp_data.N_scaled), rtol=1e-5)
