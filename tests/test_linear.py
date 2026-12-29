"""
Linear baseline (src/models/baselines/linear.py): ridge on the last n_lags values, rolled out.
"""
import dataclasses
import subprocess
from pathlib import Path
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.models.baselines.linear import Linear, fit_ridge, lag_matrix
from src.models.model_builder import build_model
from src.models.model_utils.observation_models import GaussianNoise
from src.utils.load_run import load_model
from src.utils.post_run_analysis import build_run_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO_ROOT / "configs")
KEY = jax.random.PRNGKey(0)
# COVID Germany wave 1, train days 0-30, forecast days 31-99 (as in test_persistence.py)
OVERRIDES = ["architecture=linear", "experiments=forecast", "data=covid_counts_max",
             "experiments.train_end=30", "experiments.horizon=69"]


def _setup(overrides=()):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=OVERRIDES + list(overrides))
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return cfg, exp_data, build_model(cfg, exp_data=exp_data, key=KEY)


def test_lag_matrix():
    lags = lag_matrix(jnp.array([1.0, 2.0, 5.0]), 2)
    assert jnp.array_equal(lags, jnp.array([[1.0, 1.0], [1.0, 1.0], [1.0, 2.0]]))


def test_fit_recovers_known_weights():
    """Data made with known weights, without noise: ridge = 0 finds them again."""
    true = np.array([0.3, -0.8])
    # flat, then one jump: before the jump all differences are 0, so it can't bias the fit
    y = [1.0, 1.0, 1.0, 2.0]
    for _ in range(20):
        lags = np.array(y[-3:])
        y.append(lags[-1] + true @ (lags[:-1] - lags[-1]))
    np.testing.assert_allclose(fit_ridge(np.array(y), n_lags=3, ridge=0.0), true, atol=1e-6)


def test_fit_does_not_depend_on_the_scaling():
    """The same ridge gives the same weights on counts, scaled and shifted data."""
    y = np.array([3.0, 5.0, 9.0, 20.0, 35.0, 50.0, 48.0, 40.0])
    weights = fit_ridge(y, n_lags=3, ridge=0.1)
    np.testing.assert_allclose(fit_ridge(y / 50, 3, 0.1), weights, rtol=1e-6)
    np.testing.assert_allclose(fit_ridge((y - 20) / 7, 3, 0.1), weights, rtol=1e-6)


def test_large_ridge_is_persistence():
    cfg, exp_data, model = _setup(["architecture.model.ridge=1e12"])
    trained, _ = model.train(cfg, exp_data)
    n_train = exp_data.training.y.shape[0]
    np.testing.assert_allclose(trained.forecast(exp_data).obs[n_train:],
                               exp_data.training.y[-1], rtol=1e-5)


def test_forecast_is_a_rollout():
    """The scan gives the same forecast as a plain loop on the model's own predictions."""
    cfg, exp_data, model = _setup()
    trained, history = model.train(cfg, exp_data)
    fc = trained.forecast(exp_data)
    y = exp_data.training.y
    n_train = y.shape[0]

    assert len(history["train/loss"]) == 1
    assert fc.obs.shape == exp_data.full_window.y.shape
    np.testing.assert_array_equal(fc.obs[:n_train], trained(model_input=exp_data.training))
    values, w = [float(v) for v in y], np.asarray(trained.weights)
    for _ in range(fc.obs.shape[0] - n_train):
        lags = np.array(values[-3:])
        values.append(max(lags[-1] + w @ (lags[:-1] - lags[-1]), 0.0))
    np.testing.assert_allclose(fc.obs[n_train:], values[n_train:], rtol=1e-4)


def test_forecast_does_not_see_the_forecast_days():
    cfg, exp_data, model = _setup()
    trained, _ = model.train(cfg, exp_data)
    n_train = exp_data.training.y.shape[0]
    full = exp_data.full_window
    hidden = eqx.tree_at(lambda s: s.y, full, full.y.at[n_train:].set(jnp.nan))
    exp_hidden = dataclasses.replace(exp_data, full_window=hidden)
    np.testing.assert_array_equal(trained.forecast(exp_hidden).obs, trained.forecast(exp_data).obs)


def test_forecast_never_negative():
    """A steep fall is not continued below 0 counts."""
    _, exp_data, model = _setup()
    falling = eqx.tree_at(lambda m: (m.weights, m.history), model,
                          (jnp.array([0.0, -1.0]), jnp.array([0.9, 0.5, 0.1])))
    n_train = exp_data.training.y.shape[0]
    assert jnp.all(falling.forecast(exp_data).obs[n_train:] == 0.0)


def test_refuses_bad_settings():
    _, exp_data, _ = _setup()
    kwargs = dict(model_input=exp_data.training, target_scaler=exp_data.target_scaler)
    with pytest.raises(ValueError, match="no observation model"):
        Linear(**kwargs, n_lags=3, ridge=0.1, noise=GaussianNoise(sigma_init=0.1))
    with pytest.raises(ValueError, match="n_lags"):
        Linear(**kwargs, n_lags=1, ridge=0.1)
    with pytest.raises(ValueError, match="ridge"):
        Linear(**kwargs, n_lags=3, ridge=-1.0)


@pytest.mark.integration
def test_linear_pipeline(tmp_path):
    """main.py end to end: results, run_summary.csv, and load_model gives back the predictions."""
    run_dir = tmp_path / "LINEAR"
    cmd = [
        "uv", "run", "python", "main.py", *OVERRIDES,
        f"hydra.run.dir={run_dir}",
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=true",
        "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    assert (run_dir / "plots" / "master_panel_linear.png").exists()
    summary = pd.read_csv(run_dir / "run_summary.csv")
    assert summary.loc[0, "model"] == "linear"
    assert summary.loc[0, "model_family"] == "baseline"

    model, loaded_run, exp_data = load_model(run_dir)
    assert isinstance(model, Linear)
    analysis, _ = build_run_analysis(cfg=loaded_run.cfg, exp_data=exp_data, model=model)
    np.testing.assert_array_equal(analysis["preds_raw"], loaded_run.results["preds_raw"])
