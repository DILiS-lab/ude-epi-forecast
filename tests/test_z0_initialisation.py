"""
z0 initialisation: constructor (initial_conditions.py) + constraint (z0_constraints.py).

The data scaler is only a change of units, so the initial state read back in people
must not depend on it. Each test builds z0 the way BaseODE does: scale the data and N
once, run the constructor on the scaled inputs, apply the constraint, then multiply
back by the scale.

Worked example (sir_data, first observation 10 people, scale 160): the constructor's
guess is I0 = 10 / 0.2 = 50 people. Before the fix the constraint returned 0.86 people
under scale 160 and 50 under scale 1.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.data.data_structures import make_series_data
from src.data.data_scalings import MaxScaler
from src.models.model_utils import initial_conditions as ic
from src.models.model_utils.z0_constraints import (
    compartment_flow_early,
    mass_conservation_on_s0,
    no_recovered_compartment,
)

KEY = jax.random.PRNGKey(0)
N_RAW = 1010.0                                  # population, people
Y_RAW = jnp.array([10.0, 11.0, 13.0, 16.0])     # observations, people; first is 10
SCALE_MAX = 160.0                               # like y_scaler: max on sir_synthetic
SCALE_IDENTITY = 1.0                            # like y_scaler: identity


def physical_z0(constructor, constraint, scale: float) -> np.ndarray:
    """z0 in people, built through the same steps as BaseODE.__init__ and BaseODE.z0."""
    scaler = MaxScaler(max_val=scale)
    y_scaled = scaler.transform(Y_RAW)
    N_scaled = float(scaler.transform(jnp.asarray(N_RAW)))
    model_input = make_series_data(ts_raw=np.arange(Y_RAW.shape[0]), y=y_scaled,
                                   t0_raw=0.0, grid_step=1.0, t_scale=1.0)

    z0_free = constructor(model_input, KEY, N_model=N_scaled)
    z0_scaled = constraint(z0_free, N_scaled, scaler)
    return np.asarray(scaler.inverse_transform(z0_scaled))


# every constructor that feeds compartment_flow_early or no_recovered_compartment
CASES = [
    (ic.sir_data,            compartment_flow_early),
    (ic.sir_syn_data,        compartment_flow_early),
    (ic.sir_rand,            compartment_flow_early),
    (ic.si_rand,             no_recovered_compartment),
    (ic.seir_data,           compartment_flow_early),
    (ic.seir_random_uniform, compartment_flow_early),
    (ic.seir_random_normal,  compartment_flow_early),
    (ic.seis_data,           no_recovered_compartment),
    (ic.seis_rand,           no_recovered_compartment),
    (ic.siar_data,           compartment_flow_early),
    (ic.siar_rand,           compartment_flow_early),
    (ic.seiar_syn_data,      compartment_flow_early),
    (ic.sepiar_syn_data,     compartment_flow_early),
    (ic.seir_pop,            mass_conservation_on_s0),
]
CASE_IDS = [constructor.__name__ for constructor, _ in CASES]


@pytest.mark.parametrize("constructor, constraint", CASES, ids=CASE_IDS)
def test_z0_in_people_independent_of_data_scale(constructor, constraint):
    z0_max = physical_z0(constructor, constraint, SCALE_MAX)
    z0_identity = physical_z0(constructor, constraint, SCALE_IDENTITY)

    np.testing.assert_allclose(z0_max, z0_identity, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("constructor, constraint", CASES, ids=CASE_IDS)
def test_z0_is_positive(constructor, constraint):
    z0 = physical_z0(constructor, constraint, SCALE_MAX)

    assert np.all(np.isfinite(z0))
    assert np.all(z0 >= 0.0)
    assert z0[0] > 0.0          # S0


@pytest.mark.parametrize("constructor, constraint", CASES, ids=CASE_IDS)
def test_z0_sums_to_population(constructor, constraint):
    z0 = physical_z0(constructor, constraint, SCALE_MAX)

    np.testing.assert_allclose(np.sum(z0), N_RAW, rtol=1e-5)


@pytest.mark.parametrize("scale", [SCALE_MAX, SCALE_IDENTITY])
def test_sir_data_returns_its_guess(scale):
    # guess: I0 = first observation / gamma_guess = 10 / 0.2 = 50 people
    S0, I0, R0 = physical_z0(ic.sir_data, compartment_flow_early, scale)

    np.testing.assert_allclose(I0, 50.0, rtol=1e-5)
    np.testing.assert_allclose(S0, N_RAW - 50.0, rtol=1e-5)
    assert R0 == 0.0


@pytest.mark.parametrize("scale", [SCALE_MAX, SCALE_IDENTITY])
def test_sir_syn_data_starts_at_first_observation(scale):
    # for data observing I directly (sir_synthetic): I0 = first observation = 10 people
    _, I0, _ = physical_z0(ic.sir_syn_data, compartment_flow_early, scale)

    np.testing.assert_allclose(I0, 10.0, rtol=1e-5)


@pytest.mark.parametrize("scale", [SCALE_MAX, SCALE_IDENTITY])
def test_seir_data_returns_its_guess(scale):
    # guess: E0 = 10 / sigma_guess = 10 / 0.3, I0 = (sigma_guess / gamma_guess) * E0 = 50
    _, E0, I0, _ = physical_z0(ic.seir_data, compartment_flow_early, scale)

    np.testing.assert_allclose(E0, 10.0 / 0.3, rtol=1e-5)
    np.testing.assert_allclose(I0, 50.0, rtol=1e-5)


def test_constraint_is_a_softmax_split_of_N():
    # the constraint must not rescale: whatever scaler it is handed, it splits N into
    # (S0, free compartments, R0 = 0), and encode_free inverts it exactly
    guess = jnp.array([0.3124], dtype=jnp.float32)
    N_scaled = 6.3104

    z0 = compartment_flow_early(ic.encode_free(guess, N_scaled), N_scaled,
                                MaxScaler(max_val=SCALE_MAX))

    np.testing.assert_allclose(z0[1], guess[0], rtol=1e-5)
    np.testing.assert_allclose(z0[0], N_scaled - guess[0], rtol=1e-5)
    assert z0[2] == 0.0


def test_mass_conservation_on_s0_returns_its_guess():
    # S0 takes the rest of N: S0 = N - sum(guess)
    # z0 = (S0, E0, I0, R0) = (S0, guess), guess = (E0, I0, R0) all trainable
    guess = jnp.array([0.01, 0.02, 0.03], dtype=jnp.float32)
    N_scaled = 6.3140

    z0 = mass_conservation_on_s0(ic.encode_free(guess, N_scaled), N_scaled,
                                 MaxScaler(max_val=SCALE_MAX))

    np.testing.assert_allclose(z0[1:], guess, rtol=1e-5)
    np.testing.assert_allclose(z0[0], N_scaled - jnp.sum(guess), rtol=1e-5)


def test_S0_stays_positive_however_large_z0_free():
    z0 = compartment_flow_early(jnp.array([50.0]), 6.3104, MaxScaler(max_val=SCALE_MAX))

    assert np.all(np.asarray(z0) >= 0.0)
    np.testing.assert_allclose(np.sum(z0), 6.3104, rtol=1e-5)


def relative_step(scale: float, step: float) -> float:
    """I0 after a step in z0_free, divided by I0 before, for sir_data at the given scale."""
    scaler = MaxScaler(max_val=scale)
    N_scaled = float(scaler.transform(jnp.asarray(N_RAW)))
    model_input = make_series_data(ts_raw=np.arange(Y_RAW.shape[0]), y=scaler.transform(Y_RAW),
                                   t0_raw=0.0, grid_step=1.0, t_scale=1.0)
    z0_free = ic.sir_data(model_input, KEY, N_model=N_scaled)
    I0_before = compartment_flow_early(z0_free, N_scaled, scaler)[1]
    I0_after = compartment_flow_early(z0_free + step, N_scaled, scaler)[1]
    return float(I0_after / I0_before)


def test_z0_free_step_is_the_same_relative_change_at_any_scale():
    # a step of 0.02 in z0_free changes I0 by the same factor whether z0 is in people
    # (scale 1) or divided by 160. With softplus the same step moved I0 by a fixed
    # amount: 0.05 % of 37 people at scale 1, about 2 % at scale 160.
    np.testing.assert_allclose(relative_step(SCALE_MAX, 0.02),
                               relative_step(SCALE_IDENTITY, 0.02), rtol=1e-5)


def test_z0_free_step_is_about_a_percentage_while_small():
    # I0 = 50 of N = 1010: the softmax is close to N * exp(z0_free), so a step of 0.02
    # changes I0 by close to e^0.02 (exactly e^0.02 * (1 + r) / (1 + r e^0.02), r = I0/S0)
    np.testing.assert_allclose(relative_step(SCALE_IDENTITY, 0.02), np.exp(0.02), rtol=2e-3)
