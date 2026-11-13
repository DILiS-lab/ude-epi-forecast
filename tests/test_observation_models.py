"""
Tests for the observation (noise) models (src/models/model_utils/observation_models.py, issue #82)
and their wiring: noise config group, obs_nll loss, "noise" optimizer group, saved predictive std.

Tests:
    test_nll_matches_scipy                    - each family's NLL equals scipy's -logpdf / -logpmf
    test_nll_invariant_to_max_scaling_nb      - NB NLL is in counts: same value for raw and max-scaled data
    test_std_matches_samples                  - std() agrees with sample_from_moments' sample std,
                                                and the samples' mean is the prediction
    test_hetero_starts_at_sigma_init          - the variance network starts at ~sigma_init everywhere
    test_noise_does_not_change_other_draws    - adding a noise model leaves z0, kinetic params, network
                                                weights of a seed unchanged
    test_noise_param_group                    - model.noise -> optimizer group "noise"
    test_obs_nll_needs_noise                  - obs_nll without an observation model raises
    test_nb_needs_counts                      - negative binomial on fraction data raises
    test_noise_with_wrong_loss_raises         - a noise model with loss mse raises in the orchestrator
    test_one_train_step_finite                - every deep_ensembles arm: one train step, finite loss
                                                and gradients reaching the noise parameters
    test_init_from_residuals                  - each family's residual fit recovers the true noise level
    test_warmup_two_phases                    - training.warmup: noise unchanged in phase 1, set from the
                                                residuals at the switch, epochs count on, history joined
    test_warmup_validation                    - bad warm-up configs raise
    test_pipeline_noise_arm                   - full run, saves noise_family and preds_std_raw (integration)
"""
import glob
import subprocess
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
    sample_from_moments)
from src.training.loss_functions import obs_nll_loss
from src.training.optimizers import build_optimizer, param_group_labels
from src.training.train_orchestrator import train_orchestrator
from src.training.train_step import train_step

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO_ROOT / "configs")
KEY = jax.random.PRNGKey(0)
ARMS = ("gaussian", "gaussian_hetero", "negative_binomial", "log_normal")

MU = jnp.array([20.0, 300.0, 4000.0])     # counts
Y = jnp.array([33.0, 250.0, 5100.0])


def _compose(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def _build(overrides):
    cfg = _compose(overrides)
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


@pytest.mark.parametrize("noise", [
    GaussianNoise(sigma_init=150.0),
    HeteroscedasticGaussianNoise(sigma_init=150.0, width_size=8, depth=1, key=KEY),
    NegativeBinomialNoise(phi_init=7.0),
    LogNormalNoise(s_init=0.4),
])
def test_std_matches_samples(noise):
    scaler = IdentityScaler()
    std = np.asarray(noise.std(MU, scaler))
    samples = sample_from_moments(noise.family, np.random.default_rng(0), np.asarray(MU), std, 200_000)
    np.testing.assert_allclose(samples.std(axis=0), std, rtol=0.03)
    np.testing.assert_allclose(samples.mean(axis=0), MU, rtol=0.03)


def test_hetero_starts_at_sigma_init():
    h = HeteroscedasticGaussianNoise(sigma_init=0.1, width_size=16, depth=2, key=KEY)
    sig = h.sigma(jnp.linspace(0.0, 1.5, 20))
    np.testing.assert_allclose(sig, 0.1, rtol=0.05)


def test_noise_does_not_change_other_draws():
    base = ["presets=deep_ensembles_mse", "ode_init.row=3", "experiments.seed=3"]
    _, _, plain = _build(base)
    _, _, noisy = _build([*base, "noise=negative_binomial", "training.loss=obs_nll"])
    assert plain.noise is None and noisy.noise is not None
    for a, b in zip(jax.tree.leaves(eqx.filter(plain, eqx.is_array)),
                    jax.tree.leaves(eqx.filter(eqx.tree_at(lambda m: m.noise, noisy, None,
                                                           is_leaf=lambda x: x is None),
                                               eqx.is_array))):
        np.testing.assert_array_equal(a, b)


def test_noise_param_group():
    _, _, model = _build(["presets=deep_ensembles_gaussian_hetero"])
    labels = param_group_labels(eqx.filter(model, eqx.is_array))
    paths = {jax.tree_util.keystr(p): l for p, l in jax.tree_util.tree_leaves_with_path(labels)}
    noise_paths = [p for p in paths if p.startswith(".noise")]
    assert noise_paths and all(paths[p] == "noise" for p in noise_paths)


def test_obs_nll_needs_noise():
    _, exp_data, model = _build(["presets=deep_ensembles_mse"])
    with pytest.raises(ValueError, match="needs an observation model"):
        obs_nll_loss(model, exp_data.training)


def test_nb_needs_counts():
    with pytest.raises(ValueError, match="only defined on counts"):
        _build(["presets=deep_ensembles_negative_binomial",
                "data.modelling_space.observation_space=fractions"])


def test_noise_with_wrong_loss_raises():
    cfg, exp_data, model = _build(["presets=deep_ensembles_negative_binomial", "training.loss=mse"])
    with pytest.raises(ValueError, match="needs training.loss=obs_nll"):
        train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)


@pytest.mark.parametrize("arm", ARMS)
def test_one_train_step_finite(arm):
    cfg, exp_data, model = _build([f"presets=deep_ensembles_{arm}"])
    optimizer = build_optimizer(cfg.training)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    before = eqx.filter(model.noise, eqx.is_array)
    model, _, loss = train_step(model, opt_state, optimizer, obs_nll_loss,
                                model_input=exp_data.training)
    assert np.isfinite(float(loss))
    after = eqx.filter(model.noise, eqx.is_array)
    moved = [not np.allclose(a, b) for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after))]
    assert any(moved), "noise parameters got no update"


def test_init_from_residuals():
    rng = np.random.default_rng(0)
    mu = jnp.asarray(rng.uniform(200.0, 5000.0, 20_000))          # counts
    ident = IdentityScaler()

    y = mu + 150.0 * rng.standard_normal(mu.shape)
    g = GaussianNoise(sigma_init=1.0).init_from_residuals(mu, jnp.asarray(y), ident)
    np.testing.assert_allclose(float(g.sigma()), 150.0, rtol=0.02)
    h = HeteroscedasticGaussianNoise(sigma_init=1.0, width_size=8, depth=1, key=KEY)
    h = h.init_from_residuals(mu, jnp.asarray(y), ident)
    np.testing.assert_allclose(h.sigma(mu[:50]), 150.0, rtol=0.05)

    phi = 12.0
    y = rng.negative_binomial(phi, phi / (phi + np.asarray(mu))).astype(np.float32)
    nb = NegativeBinomialNoise(phi_init=1.0).init_from_residuals(mu, jnp.asarray(y), ident)
    np.testing.assert_allclose(float(nb.phi()), phi, rtol=0.05)

    s = 0.3
    y = np.asarray(mu) * np.exp(-0.5 * s ** 2 + s * rng.standard_normal(mu.shape))
    ln = LogNormalNoise(s_init=1.0).init_from_residuals(mu, jnp.asarray(y), ident)
    np.testing.assert_allclose(float(ln.s()), s, rtol=0.02)


def _warmup_cfg_overrides(arm="log_normal", **warm):
    w = {"epochs": 3, "loss": "mse", "noise_init": "residuals", **warm}
    return [f"presets=deep_ensembles_{arm}", "training.num_epochs=6", "training.print_every=999999",
            *[f"+training.warmup.{k}={v}" for k, v in w.items()]]


@pytest.mark.parametrize("arm", ARMS)
def test_warmup_two_phases(arm, monkeypatch):
    cfg, exp_data, model = _build(_warmup_cfg_overrides(arm))
    import src.training.train_orchestrator as orch
    seen = []
    real_runner = orch.training_runner

    def spy(**kw):
        seen.append((kw.get("num_epochs"), kw.get("epoch_offset", 0),
                     eqx.filter(kw["model"].noise, eqx.is_array)))
        out = real_runner(**kw)
        seen[-1] += (eqx.filter(out[0].noise, eqx.is_array),)
        return out

    monkeypatch.setattr(orch, "training_runner", spy)
    trained, history = train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)
    (n1, off1, noise_in1, noise_out1), (n2, off2, noise_in2, _) = seen
    assert (n1, off1, n2, off2) == (3, 0, 3, 3)
    # phase 1 (mean-only loss) leaves the noise parameters alone ...
    for a, b in zip(jax.tree.leaves(noise_in1), jax.tree.leaves(noise_out1)):
        np.testing.assert_array_equal(a, b)
    # ... and the switch sets them from the residuals
    changed = [not np.allclose(a, b) for a, b in zip(jax.tree.leaves(noise_out1), jax.tree.leaves(noise_in2))]
    assert any(changed)
    assert history["train/epoch"] == list(range(6))
    assert len(history["train/loss"]) == 6
    assert history["train/final_epoch"] == 5 and history["train/warmup_epochs"] == 3
    assert all(np.isfinite(history["train/loss"]))


def test_warmup_noise_init_config_keeps_noise(monkeypatch):
    cfg, exp_data, model = _build(_warmup_cfg_overrides(noise_init="config"))
    import src.training.train_orchestrator as orch
    seen = []
    real_runner = orch.training_runner
    monkeypatch.setattr(orch, "training_runner", lambda **kw: (
        seen.append(float(kw["model"].noise.s())), real_runner(**kw))[1])
    train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)
    assert seen[0] == seen[1]   # no gradient in phase 1, no reset at the switch


@pytest.mark.parametrize("overrides, match", [
    (["presets=deep_ensembles_mse", "training.num_epochs=6", "+training.warmup.epochs=3",
      "+training.warmup.loss=mse"], "needs an observation model"),
    (_warmup_cfg_overrides(epochs=6), "must be in"),
    (_warmup_cfg_overrides(loss="obs_nll"), "mean only"),
    (_warmup_cfg_overrides(noise_init="zero"), "residuals or config"),
])
def test_warmup_validation(overrides, match):
    cfg, exp_data, model = _build(overrides)
    with pytest.raises(ValueError, match=match):
        train_orchestrator(cfg=cfg, model_input=exp_data.training, model=model)


@pytest.mark.integration
def test_pipeline_noise_arm(tmp_path):
    # the preset is a Latin hypercube multistart: a multirun, the starts table written before the jobs
    sweep_dir = tmp_path / "NOISE"
    cmd = [
        "uv", "run", "python", "run_forecast.py", "-m",
        "presets=deep_ensembles_negative_binomial", "ode_init.n_starts=1",
        f"hydra.sweep.dir={sweep_dir}",
        "training.num_epochs=10", "training.print_every=999999",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert "✓ Run finished" in result.stdout, result.stdout[-3000:] + result.stderr[-3000:]
    z = np.load(glob.glob(str(sweep_dir / "0" / "*_results.npz"))[0])
    assert str(z["noise_family"]) == "negative_binomial"
    assert z["preds_std_raw"].shape == z["preds_raw"].shape
    assert np.all(z["preds_std_raw"] > 0)
    assert "model/noise_phi" in z.files
