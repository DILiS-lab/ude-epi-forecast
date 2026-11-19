"""
UQ bands in post_run_analysis (_noise_std).

The band is mean ± k * std, with std from the noise model. Before the noise wrappers,
every (mean, noise) tuple was read as (mean, log_var), so a NegBinNoise run with r = 5
got std = sqrt(5) ≈ 2.2 at every time point instead of sqrt(mu + mu**2 / r): bands about
200x too narrow at 1000 cases, flat, and no error. These tests pin that each noise model
gets its own formula.
"""
from types import SimpleNamespace

import jax
import numpy as np
import scipy.stats as st

from src.models.model_utils.prediction_maps import (
    HeteroscedasticNoise, LogNormalNoise, NegBinNoise, PredictShedding,
)
from src.utils.post_run_analysis import _noise_std

MEAN = np.array([10.0, 100.0, 1000.0])
SCALER = SimpleNamespace(max_val=10.0)   # stands in for MaxScaler


def _inner():
    return PredictShedding(idx=[1])


def test_negbin_band_uses_dispersion_not_log_var():
    """NegBinNoise: std = sqrt(mu + mu**2 / r); at 1000 cases with r = 5 that is ~448,
    not the sqrt(exp(log 5)) ≈ 2.2 the old log_var reading gave."""
    r = 5.0
    predictor = NegBinNoise(mean_map=_inner(), log_r_init=np.log(r))

    std = _noise_std(predictor, MEAN, np.log(r), SCALER)

    np.testing.assert_allclose(std, np.sqrt(MEAN + MEAN ** 2 / r), rtol=1e-5)
    assert std[-1] > 400.0


def test_lognormal_band_uses_lognormal_std():
    """LogNormalNoise: the log-normal's std for median mu and sigma (grows with mu)."""
    sigma = 0.5
    predictor = LogNormalNoise(mean_map=_inner(), log_sigma_init=np.log(sigma))

    std = _noise_std(predictor, MEAN, np.log(sigma), SCALER)

    np.testing.assert_allclose(std, st.lognorm.std(sigma, scale=MEAN), rtol=1e-5)


def test_heteroscedastic_band_uses_log_var_times_scale():
    """HeteroscedasticNoise: noise is log_var in scaled units, std = sqrt(exp(log_var)) *
    max_val; log_var = 0 with max_val = 10 gives 10 at every time point."""
    predictor = HeteroscedasticNoise(mean_map=_inner(), latent_dim=4,
                                     key=jax.random.PRNGKey(0))

    std = _noise_std(predictor, MEAN, np.zeros(3), SCALER)

    np.testing.assert_allclose(std, 10.0)


def test_unknown_noise_model_raises():
    """A predictor with no band formula fails loudly instead of having its noise
    parameter read as log_var (the bug the noise wrappers fixed)."""
    import pytest
    with pytest.raises(TypeError, match="no band formula"):
        _noise_std(_inner(), MEAN, np.zeros(3), SCALER)
