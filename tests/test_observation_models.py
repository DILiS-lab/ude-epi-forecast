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
    test_init_from_residuals                  - each family recovers its noise parameter from
                                                residuals, also with data_scale != 1
    test_warmup_two_phases                    - training.warmup: mean-only phase leaves the noise alone,
                                                the switch sets it from the residuals, epochs count on
    test_warmup_noise_init_config_keeps_noise - noise_init: config keeps the start values at the switch
    test_warmup_validation                    - bad training.warmup settings raise
    test_warmup_with_combined_loss            - phase 2 can be obs_nll inside a CombinedLoss
"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.data.data_scalings import IdentityScaler, MaxScaler
from src.models.model_builder import build_model
from src.models.model_utils.observation_models import (
    GaussianNoise, HeteroscedasticGaussianNoise, LogNormalNoise, NegativeBinomialNoise,
    PoissonNoise)
from src.training.optimizers import param_group_labels
import src.training.train_orchestrator as orch
from src.training.train_orchestrator import train_orchestrator
import src.utils.printing_reporting as pr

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


def _setup(overrides):
    """
    Returns:
        cfg, exp_data, model - config, data and model built with the given overrides
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=list(overrides))
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return cfg, exp_data, build_model(cfg, exp_data=exp_data, key=KEY)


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


# ---------------------------------------------------------------------------
# Warm-up (training.warmup) and init_from_residuals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("data_scale", [1.0, 5000.0])
def test_init_from_residuals(data_scale):
    """Each family's parameter set from residuals matches the noise the data were drawn with.
    data_scale=5000 is the unscaled case: sigma is stored as a fraction of it."""
    rng = np.random.default_rng(0)
    mu = jnp.asarray(rng.uniform(200.0, 5000.0, 20_000))          # counts
    ident = IdentityScaler()

    y = jnp.asarray(mu + 150.0 * rng.standard_normal(mu.shape))
    g = GaussianNoise(sigma_init=0.1, data_scale=data_scale).init_from_residuals(mu, y, ident)
    np.testing.assert_allclose(float(g.sigma()), 150.0, rtol=0.02)
    h = HeteroscedasticGaussianNoise(sigma_init=0.1, width_size=8, depth=1, key=KEY,
                                     data_scale=data_scale).init_from_residuals(mu, y, ident)
    np.testing.assert_allclose(h.sigma(mu[:50]), 150.0, rtol=0.05)

    phi = 12.0
    y = jnp.asarray(rng.negative_binomial(phi, phi / (phi + np.asarray(mu))).astype(np.float32))
    nb = NegativeBinomialNoise(phi_init=1.0).init_from_residuals(mu, y, ident)
    np.testing.assert_allclose(float(nb.phi()), phi, rtol=0.05)

    s = 0.3
    y = jnp.asarray(np.asarray(mu) * np.exp(-0.5 * s ** 2 + s * rng.standard_normal(mu.shape)))
    ln = LogNormalNoise(s_init=1.0).init_from_residuals(mu, y, ident)
    np.testing.assert_allclose(float(ln.s()), s, rtol=0.02)


def _warmup_overrides(noise="log_normal", **warm):
    """
    Returns:
        overrides - basic_run with an observation model, 6 epochs of which `epochs` (default 3)
                    are warm-up
    """
    w = {"epochs": 3, "loss": "mse", "noise_init": "residuals", **warm}
    return ["presets=basic_run", f"noise={noise}", "training.loss=obs_nll",
            "training.num_epochs=6", "training.print_every=999999",
            *[f"+training.warmup.{k}={v}" for k, v in w.items()]]


@pytest.mark.parametrize("noise", ["gaussian", "gaussian_hetero", "negative_binomial", "log_normal"])
def test_warmup_two_phases(noise, monkeypatch):
    """Two runner calls (3 + 3 epochs); phase 1 leaves the noise unchanged, the switch sets it
    from the residuals; the history counts epochs 0..5 across both phases."""
    cfg, exp_data, model = _setup(_warmup_overrides(noise))
    seen = []
    real_runner = orch.training_runner

    def spy(**kw):
        seen.append((kw.get("num_epochs"), kw.get("epoch_offset", 0),
                     eqx.filter(kw["model"].noise, eqx.is_array)))
        out = real_runner(**kw)
        seen[-1] += (eqx.filter(out[0].noise, eqx.is_array),)
        return out

    monkeypatch.setattr(orch, "training_runner", spy)
    _, history = train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)
    (n1, off1, noise_in1, noise_out1), (n2, off2, noise_in2, _) = seen
    assert (n1, off1, n2, off2) == (3, 0, 3, 3)
    for a, b in zip(jax.tree.leaves(noise_in1), jax.tree.leaves(noise_out1)):
        np.testing.assert_array_equal(a, b)
    assert any(not np.allclose(a, b) for a, b in
               zip(jax.tree.leaves(noise_out1), jax.tree.leaves(noise_in2)))
    assert history["train/epoch"] == list(range(6))
    assert history["train/final_epoch"] == 5 and history["train/warmup_epochs"] == 3
    assert all(np.isfinite(history["train/loss"]))


def test_warmup_report_and_log_callback(tmp_path):
    """
    The run report has one table per phase, each under its own loss, with a row every
    print_every epochs; log_callback gets every epoch of both phases, counting on.
    """
    cfg, exp_data, model = _setup(_warmup_overrides() + ["training.print_every=2"])
    steps = []
    model, history = train_orchestrator(
        cfg=cfg, model_input=exp_data.training, model=model,
        log_callback=lambda row, step=None: steps.append((step, row["train/epoch"])))
    assert steps == [(e, e) for e in range(6)]

    path = tmp_path / "run_report.txt"
    assert pr.write_run_report(path, cfg=cfg, model=model, history=history, train_seconds=1.0)
    text = path.read_text()
    assert "Phase 1 of 2, warm-up: mse, epochs 0 to 2" in text
    assert "Phase 2 of 2: obs_nll, epochs 3 to 5" in text
    # warm-up rows: epochs 0 and 2, with an RMSE column; phase 2 rows: epoch 4, no RMSE
    rows = [line.split("|") for line in text.splitlines()
            if "|" in line and line.split("|")[0].strip().isdigit()]
    assert [int(r[0]) for r in rows] == [0, 2, 4]
    assert len(rows[0]) == len(rows[2]) + 1


def test_warmup_noise_init_config_keeps_noise(monkeypatch):
    """noise_init: config: the noise parameter enters phase 2 at its config start value."""
    cfg, exp_data, model = _setup(_warmup_overrides(noise_init="config"))
    seen = []
    real_runner = orch.training_runner
    monkeypatch.setattr(orch, "training_runner", lambda **kw: (
        seen.append(float(kw["model"].noise.s())), real_runner(**kw))[1])
    train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)
    assert seen[0] == seen[1]


@pytest.mark.parametrize("overrides, match", [
    (["presets=basic_run", "training.num_epochs=6", "+training.warmup.epochs=3",
      "+training.warmup.loss=mse"], "needs an observation model"),
    (_warmup_overrides(epochs=6), "must be in"),
    (_warmup_overrides(loss="obs_nll"), "mean only"),
    (_warmup_overrides(noise_init="zero"), "residuals or config"),
], ids=["no_noise", "epochs", "loss", "noise_init"])
def test_warmup_validation(overrides, match):
    cfg, exp_data, model = _setup(overrides)
    with pytest.raises(ValueError, match=match):
        train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)


def test_warmup_with_combined_loss():
    """obs_nll plus a regulariser as training.loss: the warm-up accepts it and both phases train."""
    cfg, exp_data, model = _setup(_warmup_overrides())
    with open_dict(cfg):
        cfg.training.loss = OmegaConf.create({
            "_target_": "src.training.loss_functions.CombinedLoss",
            "terms": [{"fn": "obs_nll", "weight": 1.0},
                      {"fn": "compartment_simplex", "weight": 0.01}]})
    _, history = train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)
    assert history["train/epoch"] == list(range(6))
    assert all(np.isfinite(history["train/loss"]))
