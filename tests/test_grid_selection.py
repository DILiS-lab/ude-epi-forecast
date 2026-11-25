"""
Solver grid and observation selection (non-daily sampling, PR 1).

The ODE is solved on a regular grid (SeriesData.grid_ts) and the predictions are read
off at each observation's grid position (obs_end). For the maps that exist today (one
value per time point) this must give exactly the predictions of the old solve, which
saved only at the observation times.

Tests:
    test_gapped_days_map_onto_the_grid             - WW-style days 0,1,2,7,8,9 -> obs_end, 10-day grid
    test_time_off_the_grid_raises                  - a time between grid points is an error
    test_slice_window_keeps_grid_start_cuts_end    - curriculum slicing keeps z0's time, shortens the grid
    test_grid_prediction_equals_observation_solve  - sir_synthetic (daily) and ww_infA (gaps): same
                                                     predictions as saving at the observation times
    test_grid_starts_at_first_training_observation - z0 stays at the first observation when
                                                     train_start is earlier
    test_rates_are_per_day                         - ww_infA solve on every grid day equals SEIRS
                                                     integrated with the rates per day (none, max)
"""
import os

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from scipy.integrate import solve_ivp

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.data.data_structures import make_series_data, slice_window
from src.models.model_builder import build_model

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


def build(overrides):
    """Config, data and untrained model as run_forecast.py builds them."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = build_model(cfg, exp_data, key=jax.random.PRNGKey(0))
    return model, exp_data


def predict_at_observation_times(model, model_input):
    """The solve before the grid existed: save only at the observation times."""
    ts = model_input.ts
    sol = dfx.diffeqsolve(
        terms=dfx.ODETerm(model.vector_field),
        solver=model.solver,
        t0=ts[0],
        t1=ts[-1],
        dt0=model.dt0,
        y0=model.z0,
        args=model.default_args,
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=model.step_control,
        max_steps=int(model.max_steps),
    )
    return model.prediction(sol.ts, sol.ys)


def test_gapped_days_map_onto_the_grid():
    """Mon/Tue/Wed sampling: days 0, 1, 2, 7, 8, 9 sit at grid positions 0, 1, 2, 7, 8, 9
    of a 10-day grid, and the grid at those positions is the observation time."""
    days = np.array([0.0, 1.0, 2.0, 7.0, 8.0, 9.0])
    series = make_series_data(ts_raw=days, y=np.zeros(6), t0_raw=0.0, grid_step=1.0, t_scale=9.0)

    np.testing.assert_array_equal(series.obs_end, [0, 1, 2, 7, 8, 9])
    np.testing.assert_array_equal(series.obs_start, series.obs_end)   # point observations
    assert series.grid_ts.shape == (10,)
    np.testing.assert_allclose(series.grid_ts[series.obs_end], series.ts)


def test_time_off_the_grid_raises():
    """Day 2.5 with a 1-day grid has no grid position: building the window fails loudly
    instead of rounding the observation to a neighbouring day."""
    with pytest.raises(ValueError, match="grid"):
        make_series_data(ts_raw=np.array([0.0, 1.0, 2.5]), y=np.zeros(3),
                         t0_raw=0.0, grid_step=1.0, t_scale=1.0)


def test_slice_window_keeps_grid_start_cuts_end():
    """Keeping the first 4 observations (days 0, 1, 2, 7) keeps the grid from day 0
    (where z0 sits) up to day 7: 8 grid points."""
    days = np.array([0.0, 1.0, 2.0, 7.0, 8.0, 9.0])
    series = make_series_data(ts_raw=days, y=np.arange(6.0), t0_raw=0.0, grid_step=1.0, t_scale=1.0)

    first4 = slice_window(series, slice(0, 4))

    np.testing.assert_array_equal(first4.obs_end, [0, 1, 2, 7])
    np.testing.assert_array_equal(first4.y, [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(first4.grid_ts, np.arange(8.0))


@pytest.mark.parametrize("preset", ["sir_synthetic", "ww_infA"])
def test_grid_prediction_equals_observation_solve(preset):
    """Solving on the grid and reading off at obs_end gives the same predictions as the
    old solve at the observation times. Save times don't change the solver's steps, so
    the values agree to rounding. ww_infA has gaps (grid 150 days, 65 observations);
    sir_synthetic is daily (grid = observation days)."""
    model, exp_data = build([f"presets={preset}"])
    training = exp_data.training

    on_grid = model(model_input=training)
    at_obs = predict_at_observation_times(model, training)

    np.testing.assert_allclose(on_grid, at_obs, rtol=1e-5)
    if preset == "ww_infA":
        assert training.grid_ts.shape[0] > training.ts.shape[0]   # the gaps are on the grid


def test_grid_starts_at_first_training_observation():
    """ww_infA has no samples on days 3-6. With train_start = 3 the first training
    observation is day 7: the grid (and z0) starts there, as the solve did before the
    grid, not at the configured train_start."""
    _, exp_data = build(["presets=ww_infA", "experiments=forecast",
                         "experiments.train_start=3", "experiments.train_end=60",
                         "experiments.horizon=14"])
    t_scale = exp_data.t_scale

    first_obs_day = float(exp_data.training.ts[0]) * t_scale
    assert first_obs_day == pytest.approx(7.0)
    for window in (exp_data.training, exp_data.forecast, exp_data.full_window):
        assert float(window.grid_ts[0]) * t_scale == pytest.approx(first_obs_day)


def seirs_per_day(_t, z, beta, sigma, gamma, omega, N):
    """SEIRS right-hand side with every rate per day (same flows as src/priors/seirs.py)."""
    S, E, I, R = z
    incidence, progression = beta / N * S * I, sigma * E
    waning, recovery = omega * R, gamma * I
    return [-incidence + waning, incidence - progression,
            progression - recovery, recovery - waning]


@pytest.mark.parametrize("time_scaling", ["none", "max"])
def test_rates_are_per_day(time_scaling):
    """The kinetic parameters are per day of the data's time axis, whatever the sampling
    and the time scaling. ww_infA is sampled Mon/Tue/Wed (time_col date_diff, in days):
    the model's solve on every grid day (Thu-Sun included) must equal SEIRS integrated
    independently in days with the configured rates. If the rates were per sample step
    or per week, the two would differ by orders of magnitude.

    With time_scaling max the solver runs in model time days / t_scale and the vector
    field is multiplied by t_scale (ude.py), so the result in days must be the same."""
    # float64: in float32 rounding alone drifts ~0.5 % over 150 days, which would hide a
    # small scaling error; the context keeps x64 local to this test
    with jax.enable_x64(True):
        model, exp_data = build(["presets=ww_infA",
                                 f"data.time.time_scaling={time_scaling}",
                                 # tight tolerances, so the two solves differ only by rounding
                                 "solvers.stepsize_controller.rtol=1e-10",
                                 "solvers.stepsize_controller.atol=1e-10"])

        # switch the NN correction off: last layer weight 0 -> u = 0 -> the flows are the prior's
        for i, nn in enumerate(model.nn_raw):
            model = eqx.tree_at(lambda m, i=i: m.nn_raw[i].layers[-1].weight, model,
                                jnp.zeros_like(nn.layers[-1].weight))

        window = exp_data.full_window
        days = np.asarray(window.grid_ts) * exp_data.t_scale          # 0, 1, ..., 149
        zs_model = np.asarray(model.solve(model_input=window).ys)

        rates = {k: float(v) for k, v in model.prior.kinetic_parameters.items()}
        reference = solve_ivp(
            seirs_per_day, (days[0], days[-1]), np.asarray(model.z0), t_eval=days,
            rtol=1e-10, atol=1e-10,
            args=(rates["beta"], rates["sigma"], rates["gamma"], rates["omega"],
                  float(model.prior.N)),
        )

        np.testing.assert_allclose(zs_model, reference.y.T, rtol=1e-4)
