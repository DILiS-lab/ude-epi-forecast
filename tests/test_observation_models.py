"""
Tests for the observation (noise) models (src/models/model_utils/observation_models.py, issue #82)
and their wiring: noise config group, obs_nll loss, "noise" optimizer group, saved predictive std.

Tests:
    test_nll_matches_scipy                    - each family's NLL equals scipy's -logpdf / -logpmf
    test_nll_invariant_to_max_scaling_nb      - NB NLL is in counts: same value for raw and max-scaled data
    test_poisson_nll_matches_scipy_on_counts  - Poisson NLL equals scipy's -logpmf, on raw and max-scaled data
    test_sample_matches_mean_and_std          - sample()'s draws have the prediction as mean and std() as std
    test_quantile_matches_samples             - quantile() agrees with the empirical quantiles of sample()
    test_hetero_starts_at_sigma_init          - the variance network starts at ~sigma_init everywhere
    test_sigma_init_same_band_any_scaling     - sigma_init is a fraction of the training max: the same
                                                band in counts with identity and with max scaling
    test_noise_param_group                    - model.noise -> optimizer group "noise"
    test_nb_needs_counts                      - negative binomial on fraction data raises
"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from hydra import compose, initialize_config_dir

# importing run_forecast registers the ${...} resolvers the configs use
import run_forecast  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.data.data_scalings import IdentityScaler, MaxScaler
from src.models.model_builder import build_model
from src.models.model_utils.observation_models import (
    GaussianNoise, HeteroscedasticGaussianNoise, LogNormalNoise, NegativeBinomialNoise,
    PoissonNoise)
from src.training.optimizers import param_group_labels

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
KEY = jax.random.PRNGKey(0)

MU = jnp.array([20.0, 300.0, 4000.0])     # counts
Y = jnp.array([33.0, 250.0, 5100.0])


def _build(overrides):
    """
    Returns:
        model - built from configs/config.yaml with the given overrides
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=list(overrides))
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return build_model(cfg, exp_data=exp_data, key=KEY)


def test_nll_matches_scipy():
    ident = IdentityScaler()
    g = GaussianNoise(sigma_init=150.0)
    sigma = float(g.sigma())
    np.testing.assert_allclose(g.nll(MU, Y, ident), -stats.norm.logpdf(Y, MU, sigma), rtol=1e-5)

    nb = NegativeBinomialNoise(phi_init=7.0)
    phi = float(nb.phi())
    # scipy: n = phi, p = phi / (phi + mu)
    ref = -stats.nbinom.logpmf(np.asarray(Y), phi, phi / (phi + np.asarray(MU)))
    np.testing.assert_allclose(nb.nll(MU, Y, ident), ref, rtol=1e-4)

    ln = LogNormalNoise(s_init=0.4)
    s = float(ln.s())
    loc = np.log(np.asarray(MU)) - 0.5 * s ** 2
    ref = -stats.lognorm.logpdf(np.asarray(Y), s, scale=np.exp(loc))
    np.testing.assert_allclose(ln.nll(MU, Y, ident), ref, rtol=1e-4)
    # mean parameterisation: E[y] = mu
    np.testing.assert_allclose(stats.lognorm.mean(s, scale=np.exp(loc)), MU, rtol=1e-5)


def test_nll_invariant_to_max_scaling_nb():
    nb = NegativeBinomialNoise(phi_init=7.0)
    scaler = MaxScaler.fit(np.asarray(Y))
    np.testing.assert_allclose(nb.nll(scaler.transform(MU), scaler.transform(Y), scaler),
                               nb.nll(MU, Y, IdentityScaler()), rtol=1e-4)


def test_poisson_nll_matches_scipy_on_counts():
    # NLL equals scipy's -logpmf, and is in counts: the same for raw and max-scaled data
    p = PoissonNoise()
    ref = -stats.poisson.logpmf(np.asarray(Y), np.asarray(MU))
    np.testing.assert_allclose(p.nll(MU, Y, IdentityScaler()), ref, rtol=1e-4)
    scaler = MaxScaler.fit(np.asarray(Y))
    np.testing.assert_allclose(p.nll(scaler.transform(MU), scaler.transform(Y), scaler), ref, rtol=1e-4)


NOISES = [
    GaussianNoise(sigma_init=150.0),
    HeteroscedasticGaussianNoise(sigma_init=150.0, width_size=8, depth=1, key=KEY),
    NegativeBinomialNoise(phi_init=7.0),
    LogNormalNoise(s_init=0.4),
    PoissonNoise(),
]


@pytest.mark.parametrize("noise", NOISES)
def test_sample_matches_mean_and_std(noise):
    scaler = IdentityScaler()
    samples = noise.sample(np.random.default_rng(0), MU, scaler, 200_000)
    assert samples.shape == (200_000, MU.size)
    np.testing.assert_allclose(samples.mean(axis=0), MU, rtol=0.03)
    np.testing.assert_allclose(samples.std(axis=0), noise.std(MU, scaler), rtol=0.03)


@pytest.mark.parametrize("noise", NOISES)
def test_quantile_matches_samples(noise):
    # inverted_cdf: the empirical quantile is an observed value, like ppf for the count families
    scaler = IdentityScaler()
    samples = noise.sample(np.random.default_rng(1), MU, scaler, 200_000)
    for q in (0.05, 0.5, 0.95):
        np.testing.assert_allclose(noise.quantile(MU, scaler, q),
                                   np.quantile(samples, q, axis=0, method="inverted_cdf"),
                                   rtol=0.03)


def test_hetero_starts_at_sigma_init():
    h = HeteroscedasticGaussianNoise(sigma_init=0.1, width_size=16, depth=2, key=KEY)
    sig = h.sigma(jnp.linspace(0.0, 1.5, 20))
    np.testing.assert_allclose(sig, 0.1, rtol=0.05)


@pytest.mark.parametrize("make", [
    lambda scale: GaussianNoise(sigma_init=0.1, data_scale=scale),
    lambda scale: HeteroscedasticGaussianNoise(sigma_init=0.1, width_size=8, depth=1, key=KEY,
                                               data_scale=scale),
])
def test_sigma_init_same_band_any_scaling(make):
    # training max 5000 counts: unscaled, data_scale = 5000; max-scaled, data_scale = 1
    max_scaler = MaxScaler.fit(np.array([5000.0]))
    mean_counts = jnp.array([100.0, 2500.0, 5000.0])
    std_identity = make(5000.0).std(mean_counts, IdentityScaler())
    std_max = make(1.0).std(max_scaler.transform(mean_counts), max_scaler)
    np.testing.assert_allclose(std_identity, 500.0, rtol=0.02)     # 10 % of 5000
    np.testing.assert_allclose(std_identity, std_max, rtol=1e-4)


def test_noise_param_group():
    # gaussian_hetero: a variance network, so several arrays under model.noise
    model = _build(["presets=basic_run", "noise=gaussian_hetero", "training.loss=obs_nll"])
    labels = param_group_labels(eqx.filter(model, eqx.is_array))
    paths = {jax.tree_util.keystr(p): l for p, l in jax.tree_util.tree_leaves_with_path(labels)}
    noise_paths = [p for p in paths if p.startswith(".noise")]
    assert noise_paths and all(paths[p] == "noise" for p in noise_paths)


def test_nb_needs_counts():
    with pytest.raises(ValueError, match="only defined on counts"):
        _build(["presets=basic_run", "noise=negative_binomial", "training.loss=obs_nll",
                "data.modelling_space.observation_space=fractions"])
