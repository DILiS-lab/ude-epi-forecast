"""
Prediction maps: units, flow choice, shape and gradients.

The solver integrates in scaled time (tau = t / t_scale), so the UDE's vector_field is
t_scale times the per-day rate of change. In SIR, S only loses people through incidence,
so per day: incidence = -dS/dt = -vector_field[S] / t_scale. The flow prediction maps
used to multiply the (already per-day) flow by t_scale again, which made every flow
prediction t_scale times too large.

These compare the model with itself, so they do not depend on the data or on training.
The maps under test are built in the tests, not read from the architecture yaml (except
test_prediction_does_not_depend_on_time_scaling, which uses pure_prior.yaml's map).

Tests:
    test_flow_prediction_is_incidence_per_day             - SIR incidence (flow 0) is per day,
                                                            PredictPriorFlow and PredictFlow
    test_seir_new_cases_flow_is_per_day                   - SEIR E -> I (flow 1) is per day and
                                                            is the flow the map returns
    test_prediction_does_not_depend_on_time_scaling       - pure prior incidence is the same with
                                                            time_scaling max and none
    test_state_prediction_does_not_depend_on_time_scaling - PredictState (I) is the same with
                                                            time_scaling max and none
    test_deriv_sum_is_per_day                             - SIR dI + dR (PredictDerivSum) equals
                                                            incidence per day
    test_seir_deriv_sum_matches_flow                      - SEIR derivative sums equal the S -> E
                                                            and E -> I flows per day
    test_readout_receives_gradients                       - the NODE's PredictReadout weights get
                                                            nonzero gradients
    test_prediction_is_finite_and_one_value_per_time      - every non-UQ map returns shape (T,),
                                                            all finite
"""
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import run_forecast  # noqa: F401  # registers the OmegaConf resolvers a real run uses
from src.data import load_preprocess, build_exp_data
from src.models.model_utils.prediction_maps import (
    PredictDerivSum, PredictFlow, PredictPriorFlow, PredictState)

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


# one run per (architecture, prediction map) pair; flow 0 in SIR is S -> I incidence
@pytest.mark.parametrize("architecture, prediction", [
    ("pure_prior",           PredictPriorFlow(flow_index=0)),   # the prior's flow, no NN
    ("process_perturbative", PredictFlow(flow_index=0)),        # the NN-modulated flow
], ids=["pure_prior", "process_perturbative"])                  # readable test names
def test_flow_prediction_is_incidence_per_day(architecture, prediction):
    """
    The flow prediction maps return SIR incidence per day (-dS/dt), not t_scale times it.

    The map is built here rather than taken from the architecture yaml, so the test checks
    PredictPriorFlow / PredictFlow whatever prediction block the config has.
    """
    model, exp_data = build_sir_model(architecture)
    assert model.t_scale > 1.0   # with t_scale = 1 the old bug would not show

    # solve once; sol.ys holds the states (S, I, R) at the training times
    sol = model.solve(model_input=exp_data.training)

    # what the map says: incidence at each time
    predicted = prediction(sol.ts, sol.ys, model)

    # the same quantity from the vector field the solver integrates. Column 0 is dS/dtau,
    # in scaled time tau = t / t_scale, so dS/dtau = t_scale * dS/dt. S only loses people
    # through incidence, so incidence per day = -dS/dt = -dS/dtau / t_scale.
    # For the UDE both sides use the NN-modulated incidence, so they still agree.
    dS_dtau = jax.vmap(lambda t, z: model.vector_field(t, z, None))(sol.ts, sol.ys)[:, 0]
    incidence_per_day = -dS_dtau / model.t_scale

    # same model on both sides, so only float rounding separates them
    np.testing.assert_allclose(predicted, incidence_per_day, rtol=1e-4)



def build_seir_model(architecture: str):
    """SEIR model as run_forecast.py builds it, with time scaling on (t_scale > 1)."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            f"architecture={architecture}",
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


# flow 1 in SEIR is E -> I, the new cases flow; the UDE modulates flow 0 (S -> E)
@pytest.mark.parametrize("architecture, prediction", [
    ("pure_prior",           PredictPriorFlow(flow_index=1)),   # the prior's flow, no NN
    ("process_perturbative", PredictFlow(flow_index=1)),        # read through the UDE
], ids=["pure_prior", "process_perturbative"])
def test_seir_new_cases_flow_is_per_day(architecture, prediction):
    """
    The flow prediction maps return the SEIR E -> I flow per day, at flow index 1.
    Checks the map picks the right flow as well as the right units.
    """
    model, exp_data = build_seir_model(architecture)
    assert model.t_scale > 1.0   # with t_scale = 1 a units bug would not show

    # solve once; sol.ys holds the states (S, E, I, R) at the training times
    sol = model.solve(model_input=exp_data.training)

    # what the map says: E -> I flow at each time
    predicted = prediction(sol.ts, sol.ys, model)

    # the same quantity from the vector field: I gains sigma * E and passes gamma * I on
    # to R, so dI/dt + dR/dt = sigma * E, the E -> I flow. The vector field is in scaled
    # time, d/dtau = t_scale * d/dt, so divide by t_scale for per day.
    dz_dtau = jax.vmap(lambda t, z: model.vector_field(t, z, None))(sol.ts, sol.ys)
    new_cases_per_day = (dz_dtau[:, 2] + dz_dtau[:, 3]) / model.t_scale

    # same model on both sides, so only float rounding separates them
    np.testing.assert_allclose(predicted, new_cases_per_day, rtol=1e-4)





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
    """
    The pure prior's predicted daily incidence (its map from pure_prior.yaml,
    PredictPriorFlow) is the same with time_scaling max and none.

    t_scale only changes the units the solver counts time in, so with the same parameters
    and z0 the prediction must be the same either way (before the fix, time_scaling: max
    made it t_scale times larger).
    """
    model_scaled, data_scaled = build_sir_pure_prior("max")
    model_raw, data_raw = build_sir_pure_prior("none")
    assert model_scaled.t_scale > 1.0 and model_raw.t_scale == 1.0

    sol_scaled = model_scaled.solve(model_input=data_scaled.training)
    sol_raw = model_raw.solve(model_input=data_raw.training)
    pred_scaled = model_scaled.prediction(sol_scaled.ts, sol_scaled.ys)
    pred_raw = model_raw.prediction(sol_raw.ts, sol_raw.ys)

    np.testing.assert_allclose(pred_scaled, pred_raw, rtol=1e-4)




def test_state_prediction_does_not_depend_on_time_scaling():
    """
    PredictState returns a compartment (people), which has no time units, so
    time_scaling: max and none must give the same I(t).

    Catches a t_scale factor slipping into PredictState, as it once did into the flow maps.
    """
    model_scaled, data_scaled = build_sir_pure_prior("max")
    model_raw, data_raw = build_sir_pure_prior("none")
    assert model_scaled.t_scale > 1.0 and model_raw.t_scale == 1.0

    # solve both ways; same parameters and z0, only the solver's time units differ
    sol_scaled = model_scaled.solve(model_input=data_scaled.training)
    sol_raw = model_raw.solve(model_input=data_raw.training)

    # I is index 1 in SIR's (S, I, R); the map is built here, not read from the yaml
    state_map = PredictState(idx=1)
    pred_scaled = state_map(sol_scaled.ts, sol_scaled.ys, model_scaled)
    pred_raw = state_map(sol_raw.ts, sol_raw.ys, model_raw)

    np.testing.assert_allclose(pred_scaled, pred_raw, rtol=1e-4)






def test_deriv_sum_is_per_day():
    """
    PredictDerivSum over SIR's (I, R) equals the incidence flow per day.

    In SIR, dI/dt + dR/dt = incidence. vector_field is dz/dtau = t_scale * dz/dt, so
    PredictDerivSum divides by t_scale (before, it returned t_scale times too much).
    """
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





### for deriv sum
@pytest.mark.parametrize("start, end, flow_index", [
    (1, 4, 0),   # dE + dI + dR = beta S I / N, incidence S -> E
    (2, 4, 1),   # dI + dR = sigma E, progression E -> I (new cases in seir.yaml)
])
def test_seir_deriv_sum_matches_flow(start, end, flow_index):
    """
    In SEIR (S, E, I, R) the derivatives of the compartments after a flow sum to that flow,
    so PredictDerivSum and PredictPriorFlow give the same series per day.
    """
    model, exp_data = build_seir_pure_prior()
    assert model.t_scale > 1.0

    sol = model.solve(model_input=exp_data.training)
    deriv_sum = PredictDerivSum(start=start, end=end)(sol.ts, sol.ys, model)
    flow = PredictPriorFlow(flow_index=flow_index)(sol.ts, sol.ys, model)

    np.testing.assert_allclose(deriv_sum, flow, rtol=1e-4)


def test_readout_receives_gradients():
    """
    The NODE's learned readout (latent state -> data) gets nonzero gradients from a loss
    through the full model, so training updates it.
    """
    # mlp = the NODE, predictor = PredictReadout; it has no compartments, so the SIR prior
    # build_sir_model composes is unused
    model, exp_data = build_sir_model("mlp")

    # any loss through the full model (solve + readout) will do; only its gradient matters
    loss = lambda m: jnp.mean(m(model_input=exp_data.training) ** 2)
    grads = eqx.filter_grad(loss)(model)

    # the readout's arrays (weight, bias) must all be reachable and not all zero
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads.predictor.readout, eqx.is_array))
    assert leaves and any(bool(jnp.any(g != 0)) for g in leaves)


# every (non-UQ) prediction map, on a model it applies to; None = the model's own map
# (PredictReadout is learned, so it is taken from the built NODE rather than made here)
PREDICTION_CASES = [
    ("pure_prior",           PredictPriorFlow(flow_index=0)),
    ("pure_prior",           PredictState(idx=1)),
    ("pure_prior",           PredictDerivSum(start=1, end=3)),
    ("process_perturbative", PredictFlow(flow_index=0)),
    ("mlp",                  None),
]


@pytest.mark.parametrize("architecture, prediction", PREDICTION_CASES,
                         ids=["prior_flow", "state", "deriv_sum", "flow", "readout"])
def test_prediction_is_finite_and_one_value_per_time(architecture, prediction):
    """
    Each prediction map returns one finite value per time point: shape (T,), the shape the
    loss compares against the data.
    """
    model, exp_data = build_sir_model(architecture)
    pred_map = model.predictor if prediction is None else prediction

    sol = model.solve(model_input=exp_data.training)
    predicted = pred_map(sol.ts, sol.ys, model)

    assert predicted.shape == (sol.ts.shape[0],), f"{architecture}: shape {predicted.shape}"
    assert np.all(np.isfinite(predicted)), f"{architecture}: non-finite prediction"
