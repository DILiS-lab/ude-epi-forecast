"""
Flow prediction maps return flows per day.

The solver integrates in scaled time (tau = t / t_scale), so the UDE's vector_field is
t_scale times the per-day rate of change. In SIR, S only loses people through incidence,
so per day: incidence = -dS/dt = -vector_field[S] / t_scale. The flow prediction maps
used to multiply the (already per-day) flow by t_scale again, which made every flow
prediction t_scale times too large.

This compares the model with itself, so it does not depend on the data or on training.
"""
import os

import jax
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.model_utils.prediction_maps import PredictDerivSum, PredictPriorFlow

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


def build_sir_model(architecture: str):
    """SIR model as run_forecast.py builds it, with time scaling on (t_scale > 1)."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            f"architecture={architecture}",
            "priors=sir",
            "data=early_covid_no_scaling",
            "data.time.time_scaling=max",
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = instantiate(cfg.architecture.model, _partial_=True)(
        key=jax.random.PRNGKey(0),
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )
    return model, exp_data


@pytest.mark.parametrize("architecture", ["pure_prior", "process_perturbative"])   # PredictPriorFlow, PredictFlow
def test_flow_prediction_is_incidence_per_day(architecture):
    model, exp_data = build_sir_model(architecture)
    assert model.t_scale > 1.0   # with t_scale = 1 the old bug would not show

    sol = model.solve(model_input=exp_data.training)
    predicted = model.prediction(sol.ts, sol.ys)
    dS_dtau = jax.vmap(lambda t, z: model.vector_field(t, z, None))(sol.ts, sol.ys)[:, 0]
    incidence_per_day = -dS_dtau / model.t_scale

    np.testing.assert_allclose(predicted, incidence_per_day, rtol=1e-4)


def build_sir_pure_prior(time_scaling: str):
    """Pure SIR prior (no NN) as run_forecast.py builds it, with the given time scaling."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=pure_prior",
            "priors=sir",
            "data=early_covid_no_scaling",
            f"data.time.time_scaling={time_scaling}",
            # tight tolerances: with the default rtol = 1e-3 the two time axes differ by
            # ~3 % from step-size control alone; this test is about the physics
            "solvers.stepsize_controller.rtol=1e-8",
            "solvers.stepsize_controller.atol=1e-8",
            "solvers.max_steps=200000",
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = instantiate(cfg.architecture.model, _partial_=True)(
        key=jax.random.PRNGKey(0),
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )
    return model, exp_data


def test_prediction_does_not_depend_on_time_scaling():
    # t_scale only changes the units the solver counts time in, so with the same
    # parameters and z0 the predicted daily incidence must be the same either way
    # (before the fix, time_scaling: max made it t_scale times larger)
    model_scaled, data_scaled = build_sir_pure_prior("max")
    model_raw, data_raw = build_sir_pure_prior("none")
    assert model_scaled.t_scale > 1.0 and model_raw.t_scale == 1.0

    sol_scaled = model_scaled.solve(model_input=data_scaled.training)
    sol_raw = model_raw.solve(model_input=data_raw.training)
    pred_scaled = model_scaled.prediction(sol_scaled.ts, sol_scaled.ys)
    pred_raw = model_raw.prediction(sol_raw.ts, sol_raw.ys)

    np.testing.assert_allclose(pred_scaled, pred_raw, rtol=1e-4)


def test_deriv_sum_is_per_day():
    # In SIR, dI/dt + dR/dt = incidence, so PredictDerivSum over (I, R) must equal the
    # incidence flow per day. vector_field is dz/dtau = t_scale * dz/dt, so
    # PredictDerivSum divides by t_scale (before, it returned t_scale times too much)
    model, exp_data = build_sir_model("pure_prior")
    assert model.t_scale > 1.0

    sol = model.solve(model_input=exp_data.training)
    deriv_sum = PredictDerivSum(start=1, end=3)(sol.ts, sol.ys, model)
    incidence = PredictPriorFlow(flow_index=0)(sol.ts, sol.ys, model)

    np.testing.assert_allclose(deriv_sum, incidence, rtol=1e-4)


def build_seir_pure_prior():
    """Pure SEIR prior (no NN) as run_forecast.py builds it, with time scaling on."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=pure_prior",
            "priors=seir",
            "data=early_covid_no_scaling",
            "data.time.time_scaling=max",
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = instantiate(cfg.architecture.model, _partial_=True)(
        key=jax.random.PRNGKey(0),
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )
    return model, exp_data


@pytest.mark.parametrize("start, end, flow_index", [
    (1, 4, 0),   # dE + dI + dR = beta S I / N, incidence S -> E
    (2, 4, 1),   # dI + dR = sigma E, progression E -> I (new cases in seir.yaml)
])
def test_seir_deriv_sum_matches_flow(start, end, flow_index):
    # In SEIR (S, E, I, R) the derivatives of the compartments after a flow sum to that
    # flow, so PredictDerivSum and PredictPriorFlow must give the same series per day
    model, exp_data = build_seir_pure_prior()
    assert model.t_scale > 1.0

    sol = model.solve(model_input=exp_data.training)
    deriv_sum = PredictDerivSum(start=start, end=end)(sol.ts, sol.ys, model)
    flow = PredictPriorFlow(flow_index=flow_index)(sol.ts, sol.ys, model)

    np.testing.assert_allclose(deriv_sum, flow, rtol=1e-4)
