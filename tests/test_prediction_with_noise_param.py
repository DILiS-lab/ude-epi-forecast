"""
Noise-parameter wrapper (WithNoiseParam).

WithNoiseParam wraps a mean map and returns (mean, log_param), where log_param is one
trainable scalar that the loss reads as log_r (neg_binom) or log_sigma (lognormal_nll).
The contracts: the mean is passed through unchanged, log_param is a trainable leaf (if it
were static, training would silently keep it at log_param_init), and hydra can build the
wrapper with its mean map nested in the config, the way BaseODE builds every predictor.
"""
import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from src.models.model_utils.prediction_maps import PredictShedding, WithNoiseParam


def test_returns_inner_mean_and_log_param():
    """The wrapper returns the inner map's output unchanged, plus log_param."""
    zs = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4)
    inner = PredictShedding(idx=[1, 2], rho_init=300.0)
    predictor = WithNoiseParam(mean_map=inner, log_param_init=1.5)

    mean, log_param = predictor(None, zs, None)

    np.testing.assert_allclose(mean, inner(None, zs, None), rtol=1e-6)
    np.testing.assert_allclose(log_param, 1.5, rtol=1e-6)


def test_log_param_is_trainable():
    """log_param receives a gradient, so the optimiser updates it during training."""
    zs = jnp.ones((3, 4), dtype=jnp.float32)
    predictor = WithNoiseParam(mean_map=PredictShedding(idx=[1]), log_param_init=0.0)

    grads = eqx.filter_grad(lambda p: p(None, zs, None)[1])(predictor)

    np.testing.assert_allclose(grads.log_param, 1.0)


def test_builds_from_nested_hydra_config():
    """hydra builds the nested mean_map first and the wrapper second, with the key that
    BaseODE passes (base_ode.py: hydra.utils.instantiate(prediction, key=key_pred))."""
    cfg = OmegaConf.create({
        "_target_": "src.models.model_utils.prediction_maps.WithNoiseParam",
        "log_param_init": 1.61,
        "mean_map": {
            "_target_": "src.models.model_utils.prediction_maps.PredictShedding",
            "idx": [1, 2],
        },
    })

    predictor = hydra.utils.instantiate(cfg, key=jax.random.PRNGKey(0))

    assert isinstance(predictor.mean_map, PredictShedding)
    np.testing.assert_allclose(predictor.log_param, 1.61, rtol=1e-6)
