"""
Persistence baseline (src/models/baselines/persistence.py): last value, flat; lag 1 in sample.
"""
import subprocess
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.models.abstract_model import AbstractModel
from src.models.base_ode import BaseODE
from src.models.baselines.persistence import Persistence, lag_one
from src.models.model_builder import build_model
from src.models.model_utils.observation_models import GaussianNoise
from src.utils.load_run import load_model
from src.utils.post_run_analysis import build_run_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO_ROOT / "configs")
KEY = jax.random.PRNGKey(0)
# the deep-ensembles split: COVID Germany wave 1, train days 0-30, forecast days 31-99
OVERRIDES = ["architecture=persistence", "experiments=forecast", "data=covid_counts_max",
             "experiments.train_end=30", "experiments.horizon=69"]


def _setup(overrides=()):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=OVERRIDES + list(overrides))
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return cfg, exp_data, build_model(cfg, exp_data=exp_data, key=KEY)


def test_lag_one():
    assert jnp.array_equal(lag_one(jnp.array([1.0, 2.0, 5.0])), jnp.array([1.0, 1.0, 2.0]))


def test_built_from_config():
    _, exp_data, model = _setup()
    assert isinstance(model, Persistence)
    assert isinstance(model, AbstractModel)
    assert not isinstance(model, BaseODE)
    assert model.noise is None
    assert model.target_scaler == exp_data.target_scaler


def test_refuses_an_observation_model():
    _, exp_data, _ = _setup()
    with pytest.raises(ValueError, match="no observation model"):
        Persistence(model_input=exp_data.training, target_scaler=exp_data.target_scaler,
                    noise=GaussianNoise(sigma_init=0.1))


def test_train_history_and_last_value():
    cfg, exp_data, model = _setup()
    y = exp_data.training.y
    trained, history = model.train(cfg, exp_data)

    assert float(trained.last_value) == float(y[-1])
    # one entry: the in-sample mse of the lag-1 predictions
    assert history["train/loss"] == pytest.approx([float(jnp.mean((lag_one(y) - y) ** 2))])
    assert history["train/rmse"] == pytest.approx([float(np.sqrt(history["train/loss"][0]))])
    assert history["train/epoch"] == [0.0]
    assert history["train/final_epoch"] == 0


def test_forecast_lag_one_then_flat():
    cfg, exp_data, model = _setup()
    trained, _ = model.train(cfg, exp_data)
    fc = trained.forecast(exp_data)

    n_train = exp_data.training.y.shape[0]
    full = exp_data.full_window
    assert fc.obs.shape == full.y.shape
    assert jnp.array_equal(fc.obs[:n_train], lag_one(exp_data.training.y))
    assert jnp.all(fc.obs[n_train:] == exp_data.training.y[-1])
    # no solver grid: the grid is the observation days
    assert jnp.array_equal(fc.grid_ts, full.ts)
    assert jnp.array_equal(fc.grid, fc.obs)


def test_analysis_has_no_ode_arrays():
    cfg, exp_data, model = _setup()
    trained, _ = model.train(cfg, exp_data)
    analysis, wandb_store = build_run_analysis(cfg=cfg, exp_data=exp_data, model=trained)

    assert "compartments_raw" not in analysis and "correction_traj" not in analysis
    assert analysis["sol"] is None
    # the forecast in observation units is the last training observation
    n_train = analysis["num_train"]
    np.testing.assert_allclose(analysis["preds_raw"][n_train:], analysis["y_raw"][n_train - 1],
                               rtol=1e-5)
    assert np.isfinite(wandb_store["forecast/mse"])


@pytest.mark.integration
def test_persistence_pipeline(tmp_path):
    """
    main.py end to end, a two-run multirun with the master panel: results, run_summary.csv,
    the aggregate, and load_model gives back the saved predictions.
    """
    sweep_dir = tmp_path / "PERSISTENCE"
    cmd = [
        "uv", "run", "python", "main.py", "-m", *OVERRIDES,
        "experiments.seed=0,1",
        f"hydra.sweep.dir={sweep_dir}",
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=true",
        "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    for run in ("0", "1"):
        run_dir = sweep_dir / run
        assert (run_dir / "plots" / "master_panel_persistence.png").exists()
        summary = pd.read_csv(run_dir / "run_summary.csv")
        assert summary.loc[0, "model"] == "persistence"
        assert summary.loc[0, "model_family"] == "baseline"
        assert summary.loc[0, "prior"] == "none"
        assert np.isfinite(summary.loc[0, "train_loss_final"])

    sweep_summaries = list(sweep_dir.glob("aggregate_*/sweep_summary.csv"))
    assert len(sweep_summaries) == 1
    assert len(pd.read_csv(sweep_summaries[0])) == 2

    model, loaded_run, exp_data = load_model(sweep_dir / "0")
    assert isinstance(model, Persistence)
    analysis, _ = build_run_analysis(cfg=loaded_run.cfg, exp_data=exp_data, model=model)
    np.testing.assert_array_equal(analysis["preds_raw"], loaded_run.results["preds_raw"])
