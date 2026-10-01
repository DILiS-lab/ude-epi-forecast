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

from src.data.data_structures import SeriesData
from src.data.data_scalings import MaxScaler
from src.models.model_utils import initial_conditions as ic
from src.models.model_utils.z0_constraints import (
    compartment_flow_early,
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
    model_input = SeriesData(ts=jnp.arange(Y_RAW.shape[0], dtype=jnp.float32), y=y_scaled)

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


def test_softplus_inv_round_trip():
    x = jnp.array([1e-8, 1e-3, 0.3124, 50.0, 1e6], dtype=jnp.float32)

    np.testing.assert_allclose(jax.nn.softplus(ic.softplus_inv(x)), x, rtol=1e-5)


def test_constraint_applies_softplus_only():
    # the constraint must not rescale: whatever scaler it is handed, the free
    # compartments it returns are softplus(z0_free)
    guess = jnp.array([0.3124], dtype=jnp.float32)
    N_scaled = 6.3104

    z0 = compartment_flow_early(ic.softplus_inv(guess), N_scaled, MaxScaler(max_val=SCALE_MAX))

    np.testing.assert_allclose(z0[1], guess[0], rtol=1e-5)
    np.testing.assert_allclose(z0[0], N_scaled - guess[0], rtol=1e-5)
