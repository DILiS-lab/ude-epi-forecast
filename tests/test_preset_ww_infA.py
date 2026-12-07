"""
ww_infA preset (wastewater influenza A).

The tests build the ww_infA model the way run_forecast.py does and check that its
observation map is PredictShedding on E and I, that the prediction equals
rho * sum(z[idx]) read off the solved trajectory (so they do not depend on training),
that log_rho is trainable, and that the whole pipeline runs on it.

ww_infA is the only shipped dataset with gaps (sampled Mon/Tue/Wed), so it is the one
where the solver grid (every day) and the observation days differ in length.
"""
import os
import subprocess
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.model_utils.prediction_maps import PredictShedding

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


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
    """The ww_infA preset builds a model whose observation map is PredictShedding on E and I."""
    model, _ = build_ww_model()
    names = [model.prior.state_names[i] for i in model.predictor.idx]

    assert isinstance(model.predictor, PredictShedding)
    assert model.predictor.idx == (1, 2)   # E, I in (S, E, I, R)
    assert names == ["E", "I"]


def test_ww_prediction_is_rho_times_shedding_compartments():
    """In the built ww_infA model, the prediction from the solved trajectory equals
    rho * sum of the shedding compartments, and is finite and positive."""
    model, exp_data = build_ww_model()
    assert model.transform is None   # sol.ys is then the physical state

    sol = model.solve(model_input=exp_data.training)
    predicted = model.prediction(sol.ts, sol.ys)
    expected = model.predictor.rho * sum(sol.ys[:, i] for i in model.predictor.idx)
    np.testing.assert_allclose(predicted, expected, rtol=1e-6)
    assert np.all(np.isfinite(predicted))
    assert np.all(predicted > 0.0)


def test_ww_rho_is_trainable():
    """log_rho is a trainable leaf of the ww_infA model: it is kept by
    eqx.filter(model, eqx.is_inexact_array), which is what the optimiser updates.
    If it were static, training would silently keep rho at rho_init."""
    model, _ = build_ww_model()

    trainable = eqx.filter(model, eqx.is_inexact_array)

    assert trainable.predictor.log_rho is not None



@pytest.mark.integration
def test_ww_pipeline_runs_and_saves_master_panel(tmp_path):
    """The full pipeline on ww_infA (config -> data -> model -> training -> analysis ->
    plots -> save) runs and writes the master panel. With gaps in the data the grid
    arrays (compartments, corrections) are longer than the observation-day arrays, so a
    plot that mixes the two time axes fails here, not on the gap-free datasets."""
    run_dir = tmp_path / "WW_PIPELINE_TEST"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=ww_infA",
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",
        "training.num_epochs=5",
        "training.patience=100",
        "training.print_every=999999",
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=true",
        "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, check=False)

    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "✓ Run finished" in result.stdout
    assert list((run_dir / "plots").glob("master_panel_*.png"))

    saved = np.load(next(run_dir.glob("*_results.npz")))
    assert saved["preds_raw"].shape == saved["ts_raw"].shape                 # observation days
    assert saved["compartments_raw"].shape[0] == saved["grid_ts_raw"].shape[0]   # grid days
    assert saved["grid_ts_raw"].shape[0] > saved["ts_raw"].shape[0]
