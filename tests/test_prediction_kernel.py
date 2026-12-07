"""
PredictKernel: another map's per-day output weighted over the current and past grid days.

Tests:
    test_kernel_weights_past_days_by_hand       - hand-worked sums, incl. the days before the grid
    test_ww_monday_uses_saturday_and_sunday     - ww_infA with the kernel config: a Monday sample's
                                                  prediction uses the unobserved weekend days
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.model_builder import build_model
from src.models.model_utils.prediction_maps import PredictionMap, PredictKernel

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


class FixedSeries(PredictionMap):
    """Test double: returns a fixed per-day series, whatever the trajectory."""
    series: jax.Array

    def __call__(self, ts, zs, model, args=None):
        return self.series


def test_kernel_weights_past_days_by_hand():
    """Base series 1, 2, 4, 8 with weights (0.2, 0.5, 0.3) for (same day, 1 day, 2 days before).
    Days before the grid take the first value (1):
        day 0: 0.2*1 + 0.5*1 + 0.3*1 = 1.0
        day 1: 0.2*2 + 0.5*1 + 0.3*1 = 1.2
        day 2: 0.2*4 + 0.5*2 + 0.3*1 = 2.1
        day 3: 0.2*8 + 0.5*4 + 0.3*2 = 4.2
    A pure 2-day delay (0, 0, 1) shifts the series: 1, 1, 1, 2."""
    base = FixedSeries(series=jnp.array([1.0, 2.0, 4.0, 8.0]))
    no_trajectory = jnp.zeros((4, 1))

    kernel = PredictKernel(base=base, weights=[0.2, 0.5, 0.3])
    np.testing.assert_allclose(kernel(None, no_trajectory, None), [1.0, 1.2, 2.1, 4.2], rtol=1e-6)

    delay = PredictKernel(base=base, weights=[0.0, 0.0, 1.0])
    np.testing.assert_allclose(delay(None, no_trajectory, None), [1.0, 1.0, 1.0, 2.0], rtol=1e-6)


def test_ww_monday_uses_saturday_and_sunday():
    """ww_infA is sampled Mon/Tue/Wed (days 0, 1, 2, 7, ...). With
    architecture=process_perturb_ww_kernel the prediction for the Monday sample on day 7 is
    0.5 * rho (E+I)(7) + 0.3 * rho (E+I)(6) + 0.2 * rho (E+I)(5), from the model's own solution on
    the daily grid: days 5 and 6 are a Saturday and Sunday without data."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config",
                      overrides=["presets=ww_infA", "architecture=process_perturb_ww_kernel"])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = build_model(cfg, exp_data, key=jax.random.PRNGKey(0))
    window = exp_data.training

    assert isinstance(model.predictor, PredictKernel)
    days = np.asarray(window.grid_ts) * exp_data.t_scale
    obs_days = days[np.asarray(window.obs_end)]
    assert obs_days[3] == pytest.approx(7.0)              # 4th sample is the second Monday

    zs = np.asarray(model.solve(model_input=window).ys)   # (grid days, S E I R)
    rho = float(model.predictor.base.rho)
    shedding = rho * (zs[:, 1] + zs[:, 2])                # rho (E + I) on every grid day
    by_hand = 0.5 * shedding[7] + 0.3 * shedding[6] + 0.2 * shedding[5]

    pred = np.asarray(model(model_input=window))          # at the observation days
    assert pred[3] == pytest.approx(by_hand, rel=1e-5)
