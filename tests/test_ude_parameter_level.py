"""
Tests for UDE's "parameter" interaction_level: the NN corrects a kinetic
parameter value (e.g. beta) at time t, before it feeds into the prior's own,
unmodified flow equations -- as opposed to "process"/"deriv" levels, which
correct the flow or dz/dt directly.

These construct a minimal UDE directly (bypassing __init__, which needs
SeriesData/DataScaler/prediction configs unrelated to physical_rhs/
modulated_processes) so the tests stay fast and focused on the interaction logic.
"""
import jax
import jax.numpy as jnp
import jax.nn as jnn
import equinox as eqx
import pytest

from src.models.ude import UDE
from src.models.model_utils.ude_consistency import construction_factory, softplus_inv
from src.priors.sir import PriorSir


class ConstantKineticPara(eqx.Module):
    """Deterministic kinetic parameter: t -> fixed value."""
    value: jnp.ndarray

    def __call__(self):
        return jnp.asarray(self.value)


class ConstantNN(eqx.Module):
    """Deterministic stand-in for a correction network: ignores its input,
    always returns the same value, so expected outputs can be hand-computed."""
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


def _make_sir_ude(alpha, construction, nn_values):
    """
    kinetic_parameter_names for SIR is ("beta", "gamma"), so alpha[0]/nn_values[0]
    target beta, alpha[1]/nn_values[1] target gamma.
    """
    prior = PriorSir(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(jnp.asarray(0.5)),
        gamma=ConstantKineticPara(jnp.asarray(0.2)),
    )

    active_idx = tuple(i for i, a in enumerate(alpha) if abs(a) > 1e-12)
    active_alpha = tuple(alpha[i] for i in active_idx)
    nn_raw = tuple(ConstantNN(jnp.asarray(nn_values[i])) for i in active_idx)

    level, itype, link, link_inv = construction_factory(construction)

    ude = object.__new__(UDE)
    for name, val in [
        ("prior", prior),
        ("N", 1.0),
        ("nn_raw", nn_raw),
        ("active_idx", active_idx),
        ("active_alpha", active_alpha),
        ("construction", construction),
        ("interaction_level", level),
        ("interaction_type", itype),
        ("link", link),
        ("link_inv", link_inv),
        ("nn_input_mode", "full_state"),
        ("autonomous", False),
    ]:
        object.__setattr__(ude, name, val)
    return ude


Z = jnp.array([0.7, 0.2, 0.1])   # S, I, R
T = jnp.asarray(0.0)


def test_all_zero_alpha_matches_unmodified_derivs():
    """No active corrections -> parameter-level output must exactly equal
    the prior's own, unmodified derivs."""
    ude = _make_sir_ude(alpha=[0.0, 0.0], construction="parameter_additive", nn_values=[0.0, 0.0])
    corrected = ude.physical_rhs(T, Z)
    expected = ude.prior.derivs(T, Z)
    assert jnp.allclose(corrected, expected)


def test_single_parameter_additive_correction_matches_hand_computation():
    """Correct beta only, additive: beta_corrected = L(L_inv(beta_base) + alpha*raw_nn),
    where L/L_inv (softplus/softplus_inv) move the correction into beta's
    unconstrained coordinate and back, keeping beta_corrected >= 0.
    gamma must stay at its original, uncorrected value."""
    alpha_val, nn_val = 0.3, 0.4
    ude = _make_sir_ude(alpha=[alpha_val, 0.0], construction="parameter_additive",
                        nn_values=[nn_val, 0.0])

    beta_corrected = jnn.softplus(softplus_inv(0.5) + alpha_val * nn_val)
    gamma = 0.2                                                # untouched
    S, I, _ = Z
    incidence = beta_corrected / 1.0 * S * I
    recovery = gamma * I
    expected = jnp.array([-incidence, incidence - recovery, recovery])

    corrected = ude.physical_rhs(T, Z)
    assert jnp.allclose(corrected, expected)


def test_multi_parameter_additive_correction_matches_hand_computation():
    """Correct beta AND gamma simultaneously -- catches ordering bugs a
    single-parameter test would miss."""
    alpha = [0.3, 0.1]
    nn_values = [0.4, 0.5]
    ude = _make_sir_ude(alpha=alpha, construction="parameter_additive", nn_values=nn_values)

    beta_corrected = jnn.softplus(softplus_inv(0.5) + alpha[0] * nn_values[0])
    gamma_corrected = jnn.softplus(softplus_inv(0.2) + alpha[1] * nn_values[1])
    S, I, _ = Z
    incidence = beta_corrected / 1.0 * S * I
    recovery = gamma_corrected * I
    expected = jnp.array([-incidence, incidence - recovery, recovery])

    corrected = ude.physical_rhs(T, Z)
    assert jnp.allclose(corrected, expected)


@pytest.mark.parametrize("construction", ["parameter_perturbative", "parameter_additive"])
def test_all_constructions_produce_finite_output(construction):
    """The only two parameter-level constructions; the rest are unnameable."""
    ude = _make_sir_ude(alpha=[0.3, 0.1], construction=construction,
                        nn_values=[0.4, 0.5])
    dz = ude.physical_rhs(T, Z)
    assert dz.shape == Z.shape
    assert bool(jnp.all(jnp.isfinite(dz)))


def test_gradient_flows_through_parameter_correction():
    """Gradients must flow from physical_rhs back through the NN correction --
    required for training."""
    def loss(nn_val):
        ude = _make_sir_ude(alpha=[0.3, 0.0], construction="parameter_additive",
                            nn_values=[nn_val, 0.0])
        dz = ude.physical_rhs(T, Z)
        return jnp.sum(dz ** 2)

    grad = jax.grad(loss)(0.4)
    assert bool(jnp.isfinite(grad))
    assert grad != 0.0


def test_modulated_processes_matches_base_flows_when_inactive():
    ude = _make_sir_ude(alpha=[0.0, 0.0], construction="parameter_additive", nn_values=[0.0, 0.0])
    mod = jnp.asarray(ude.modulated_processes(T, Z))
    base = jnp.asarray(ude.prior.base_flows(T, Z))
    assert jnp.allclose(mod, base)


def test_modulated_processes_differs_from_base_flows_when_active():
    ude = _make_sir_ude(alpha=[0.3, 0.0], construction="parameter_additive", nn_values=[0.4, 0.0])
    mod = jnp.asarray(ude.modulated_processes(T, Z))
    base = jnp.asarray(ude.prior.base_flows(T, Z))
    assert not jnp.allclose(mod, base)
