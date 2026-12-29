"""
Tests for UDE's "parameter" interaction_level: the NN corrects a kinetic
parameter value (e.g. beta) at time t, before it feeds into the prior's own,
unmodified flow equations -- as opposed to "process"/"deriv" levels, which
correct the flow or dz/dt directly.

These construct a minimal UDE directly (bypassing __init__, which needs
SeriesData/DataScaler/prediction configs unrelated to physical_rhs/
modulated_processes) so the tests stay fast and focused on the interaction logic.
"""
from collections.abc import Sequence
import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import pytest

from src.models.ude import UDE
from src.models.model_utils.ude_consistency import parameter_links
from src.priors.sir import PriorSir

# config-style bounds of the two SIR parameters in these tests
BETA_BOUNDS = (0.05, 2.0)
GAMMA_BOUNDS = (0.05, 0.8)


def _two_sided_softplus_add(p, c, lower, upper):
    """parameter_additive by hand: move p onto the real line, add c, map back
    into (lower, upper) with L + softplus(x) - softplus(x - (U - L))."""
    w = upper - lower
    s = p - lower
    x = np.log(np.expm1(s)) - np.log(-np.expm1(s - w)) + c
    return lower + np.log1p(np.exp(x)) - np.log1p(np.exp(x - w))


class ConstantKineticPara(eqx.Module):
    """Deterministic kinetic parameter: t -> fixed value, with config-style bounds."""
    value: jnp.ndarray
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __call__(self):
        return jnp.asarray(self.value)


class ConstantNN(eqx.Module):
    """Deterministic stand-in for a correction network: ignores its input,
    always returns the same value, so expected outputs can be hand-computed."""
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


def _make_sir_ude(alpha: Sequence[float],
                  interaction_type: str,
                  nn_values: Sequence[float],
                  ) -> UDE:
    """
    kinetic_parameter_names for SIR is ("beta", "gamma"), so alpha[0]/nn_values[0]
    target beta, alpha[1]/nn_values[1] target gamma.

    Returns:
        ude - bare SIR UDE correcting its kinetic parameters

    Args:
        alpha - 0/1 mask of the corrected parameters, (beta, gamma)
        interaction_type - how they are corrected: "perturbative" or "additive"
        nn_values - constant network output per parameter, (beta, gamma)
    """
    prior = PriorSir(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(jnp.asarray(0.5), *BETA_BOUNDS),
        gamma=ConstantKineticPara(jnp.asarray(0.2), *GAMMA_BOUNDS),
    )

    active_idx = tuple(i for i, a in enumerate(alpha) if abs(a) > 1e-12)
    active_alpha = tuple(alpha[i] for i in active_idx)
    nn_raw = tuple(ConstantNN(jnp.asarray(nn_values[i])) for i in active_idx)

    links = parameter_links(f"parameter_{interaction_type}", prior, active_idx)

    ude = object.__new__(UDE)
    for name, val in [
        ("prior", prior),
        ("N", 1.0),
        ("nn_raw", nn_raw),
        ("active_idx", active_idx),
        ("active_alpha", active_alpha),
        ("interaction_level", "parameter"),
        ("interaction_type", interaction_type),
        ("links", links),
        ("nn_inputs", (("t", "raw"), ("S", "raw"), ("I", "raw"), ("R", "raw"))),
        ("N_people", None),
        ("autonomous", False),
    ]:
        object.__setattr__(ude, name, val)
    return ude


Z = jnp.array([0.7, 0.2, 0.1])   # S, I, R
T = jnp.asarray(0.0)


def test_all_zero_alpha_matches_unmodified_derivs():
    """No active corrections -> parameter-level output must exactly equal
    the prior's own, unmodified derivs."""
    ude = _make_sir_ude(alpha=[0.0, 0.0], interaction_type="additive", nn_values=[0.0, 0.0])
    corrected = ude.physical_rhs(T, Z)
    expected = ude.prior.derivs(T, Z)
    assert jnp.allclose(corrected, expected)


def test_single_parameter_additive_correction_matches_hand_computation():
    """Correct beta only, additive: beta moved onto the real line, alpha*nn added, mapped back into its bounds.
    gamma must stay at its original, uncorrected value."""
    alpha_val, nn_val = 0.3, 0.4
    ude = _make_sir_ude(alpha=[alpha_val, 0.0], interaction_type="additive",
                        nn_values=[nn_val, 0.0])

    beta_corrected = _two_sided_softplus_add(0.5, alpha_val * nn_val, *BETA_BOUNDS)
    gamma = 0.2                                  # untouched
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
    ude = _make_sir_ude(alpha=alpha, interaction_type="additive", nn_values=nn_values)

    beta_corrected = _two_sided_softplus_add(0.5, alpha[0] * nn_values[0], *BETA_BOUNDS)
    gamma_corrected = _two_sided_softplus_add(0.2, alpha[1] * nn_values[1], *GAMMA_BOUNDS)
    S, I, _ = Z
    incidence = beta_corrected / 1.0 * S * I
    recovery = gamma_corrected * I
    expected = jnp.array([-incidence, incidence - recovery, recovery])

    corrected = ude.physical_rhs(T, Z)
    assert jnp.allclose(corrected, expected)


@pytest.mark.parametrize("interaction_type", ["perturbative", "additive"])
def test_all_interaction_types_produce_finite_output(interaction_type):
    ude = _make_sir_ude(alpha=[0.3, 0.1], interaction_type=interaction_type,
                        nn_values=[0.4, 0.5])
    dz = ude.physical_rhs(T, Z)
    assert dz.shape == Z.shape
    assert bool(jnp.all(jnp.isfinite(dz)))


def test_gradient_flows_through_parameter_correction():
    """Gradients must flow from physical_rhs back through the NN correction --
    required for training."""
    def loss(nn_val):
        ude = _make_sir_ude(alpha=[0.3, 0.0], interaction_type="additive",
                            nn_values=[nn_val, 0.0])
        dz = ude.physical_rhs(T, Z)
        return jnp.sum(dz ** 2)

    grad = jax.grad(loss)(0.4)
    assert bool(jnp.isfinite(grad))
    assert grad != 0.0


def test_modulated_processes_matches_base_flows_when_inactive():
    ude = _make_sir_ude(alpha=[0.0, 0.0], interaction_type="additive", nn_values=[0.0, 0.0])
    mod = jnp.asarray(ude.modulated_processes(T, Z))
    base = jnp.asarray(ude.prior.base_flows(T, Z))
    assert jnp.allclose(mod, base)


def test_modulated_processes_differs_from_base_flows_when_active():
    ude = _make_sir_ude(alpha=[0.3, 0.0], interaction_type="additive", nn_values=[0.4, 0.0])
    mod = jnp.asarray(ude.modulated_processes(T, Z))
    base = jnp.asarray(ude.prior.base_flows(T, Z))
    assert not jnp.allclose(mod, base)
