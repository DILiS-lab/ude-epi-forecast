"""
Noise wrappers (NegBinNoise, LogNormalNoise, HeteroscedasticNoise).

Each wrapper calls an existing map for the mean and adds the noise:
    NegBinNoise          -> (mean, log_r)      one trainable scalar
    LogNormalNoise       -> (mean, log_sigma)  one trainable scalar
    HeteroscedasticNoise -> (mean, log_var)    a network, one value per time point
The contracts: the mean is passed through unchanged, the noise parameters are trainable
(if static, training would silently keep them at their start value), hydra can build a
wrapper with its mean map nested in the config the way BaseODE builds every predictor,
and std() gives the noise model's spread (used for the UQ bands in post_run_analysis).
"""
from types import SimpleNamespace

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from omegaconf import OmegaConf

from src.models.model_utils.prediction_maps import (
    HeteroscedasticNoise, LogNormalNoise, NegBinNoise, PredictShedding,
)

ZS = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4)   # 3 time points, 4 states
MODEL = SimpleNamespace(N=100.0)                           # HeteroscedasticNoise reads N


def _inner():
    return PredictShedding(idx=[1, 2], rho_init=300.0)


@pytest.mark.parametrize("make", [
    lambda: NegBinNoise(mean_map=_inner(), log_r_init=1.5),
    lambda: LogNormalNoise(mean_map=_inner(), log_sigma_init=1.5),
    lambda: HeteroscedasticNoise(mean_map=_inner(), latent_dim=4, key=jax.random.PRNGKey(0)),
], ids=["negbin", "lognormal", "heteroscedastic"])
def test_mean_is_the_wrapped_maps_output(make):
    """Every wrapper returns the wrapped map's output unchanged as the mean."""
    mean, _ = make()(None, ZS, MODEL)

    np.testing.assert_allclose(mean, _inner()(None, ZS, MODEL), rtol=1e-6)


@pytest.mark.parametrize("make, field", [
    (lambda: NegBinNoise(mean_map=_inner()), "log_r"),
    (lambda: LogNormalNoise(mean_map=_inner()), "log_sigma"),
], ids=["negbin", "lognormal"])
def test_scalar_noise_parameter_is_trainable(make, field):
    """log_r / log_sigma receive a gradient, so the optimiser updates them."""
    grads = eqx.filter_grad(lambda p: p(None, ZS, MODEL)[1])(make())

    np.testing.assert_allclose(getattr(grads, field), 1.0)


def test_heteroscedastic_log_var_is_one_value_per_time_point():
    """HeteroscedasticNoise's log_var comes from a network of z, one value per time point."""
    predictor = HeteroscedasticNoise(mean_map=_inner(), latent_dim=4, key=jax.random.PRNGKey(0))

    _, log_var = predictor(None, ZS, MODEL)

    assert log_var.shape == (3,)


def test_negbin_std_matches_scipy():
    """NegBinNoise.std is the negative binomial's std with mean mu and dispersion r."""
    r, mu = 5.0, np.array([10.0, 100.0, 1000.0])
    predictor = NegBinNoise(mean_map=_inner(), log_r_init=np.log(r))

    expected = st.nbinom.std(r, r / (r + mu))   # scipy's (n, p) form of mean mu

    np.testing.assert_allclose(predictor.std(mu), expected, rtol=1e-5)


def test_lognormal_std_matches_scipy():
    """LogNormalNoise.std is the log-normal's std with median mu and sigma."""
    sigma, mu = 0.5, np.array([1.0, 20.0, 300.0])
    predictor = LogNormalNoise(mean_map=_inner(), log_sigma_init=np.log(sigma))

    np.testing.assert_allclose(predictor.std(mu), st.lognorm.std(sigma, scale=mu), rtol=1e-5)


def test_builds_from_nested_hydra_config():
    """hydra builds the nested mean_map first and the wrapper second, with the key that
    BaseODE passes (base_ode.py: hydra.utils.instantiate(prediction, key=key_pred))."""
    cfg = OmegaConf.create({
        "_target_": "src.models.model_utils.prediction_maps.HeteroscedasticNoise",
        "latent_dim": 4,
        "mean_map": {
            "_target_": "src.models.model_utils.prediction_maps.PredictShedding",
            "idx": [1, 2],
        },
    })

    predictor = hydra.utils.instantiate(cfg, key=jax.random.PRNGKey(0))

    assert isinstance(predictor.mean_map, PredictShedding)
