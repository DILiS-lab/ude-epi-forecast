"""
Tests for the stored record of a UDE's correction.

post_run_analysis saves;
-base_values_traj (evaluate_base_values)
-correction_traj  (evaluate_correction)
for every run.
Evaluation, plotting and aggregation uses


    base "+" correction == the object the integrator actually used

The check here is against physical_rhs itself

The UDE is built directly (bypassing __init__, which needs hydra configs
unrelated to these methods),
with local constant stand-ins for the kinetic
parameters and the network.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from src.models.ude import UDE
from src.models.model_utils.ude_consistency import construction_factory
from src.priors.sir import PriorSir


class ConstantKineticPara(eqx.Module):
    value: jnp.ndarray

    def __call__(self):
        return jnp.asarray(self.value)


class ConstantNN(eqx.Module):
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


# SIR: flows (incidence, recovery), kinetic params (beta, gamma), states (S, I, R).
# alpha is used as a selector (1 = correct this index, 0 = leave it), as in the configs;
# here it activates index 0 at each level.
ALPHA = {
    "process_perturbative":   [1.0, 0.0],
    "process_replacement":    [1.0, 0.0],
    "parameter_perturbative": [1.0, 0.0],
    "parameter_additive":     [1.0, 0.0],
    "derivative_additive":    [1.0, 0.0, 0.0],
}
EXPECTED_LABELS = {
    "process_perturbative":   ("flow_0",),
    "process_replacement":    ("flow_0",),
    "parameter_perturbative": ("beta",),
    "parameter_additive":     ("beta",),
    "derivative_additive":    ("S",),
}
CONSTRUCTIONS_UNDER_TEST = list(ALPHA)

TS = jnp.array([0.0, 0.5])
ZS = jnp.array([[0.7, 0.2, 0.1],
                [0.6, 0.25, 0.15]])


def _make_sir_ude(construction, nn_value=0.3):
    prior = PriorSir(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(jnp.asarray(0.5)),
        gamma=ConstantKineticPara(jnp.asarray(0.2)),
    )
    alpha = ALPHA[construction]
    active_idx = tuple(i for i, a in enumerate(alpha) if abs(a) > 1e-12)
    active_alpha = tuple(alpha[i] for i in active_idx)
    nn_raw = tuple(ConstantNN(jnp.asarray(nn_value)) for _ in active_idx)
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


def _uncorrected_object(ude, t, z):
    """The full uncorrected object at (t, z), read straight off the prior."""
    prior = ude.prior
    if ude.interaction_level == "parameter":
        return jnp.stack([getattr(prior, n)() for n in prior.kinetic_parameter_names])
    if ude.interaction_level == "flow":
        return jnp.stack(list(prior.base_flows(t, z)))
    return prior.derivs(t, z)


def _rhs_from_corrected_object(ude, t, z, corrected):
    """Assemble dz/dt from a corrected object the same way each level does."""
    prior = ude.prior
    if ude.interaction_level == "parameter":
        flows = prior.base_flows(t, z, None, kinetic=tuple(corrected))
        return prior.rhs(t, z, None, *flows)
    if ude.interaction_level == "flow":
        return prior.rhs(t, z, None, *corrected)
    return corrected


@pytest.mark.parametrize("construction", CONSTRUCTIONS_UNDER_TEST)
def test_base_values_are_the_uncorrected_prior_object(construction):
    ude = _make_sir_ude(construction)
    base = ude.evaluate_base_values(TS, ZS)
    for k, (t, z) in enumerate(zip(TS, ZS)):
        obj = _uncorrected_object(ude, t, z)
        expected = jnp.stack([obj[i] for i in ude.active_idx])
        assert jnp.allclose(base[k], expected)


@pytest.mark.parametrize("construction", CONSTRUCTIONS_UNDER_TEST)
def test_base_plus_correction_reproduces_the_integrated_vector_field(construction):
    ude = _make_sir_ude(construction)
    base = ude.evaluate_base_values(TS, ZS)
    correction = ude.evaluate_correction(TS, ZS)
    for k, (t, z) in enumerate(zip(TS, ZS)):
        corrected = _uncorrected_object(ude, t, z)
        for col, i in enumerate(ude.active_idx):
            corrected = corrected.at[i].set(base[k, col] + correction[k, col])
        expected = ude.physical_rhs(t, z)
        assert jnp.allclose(_rhs_from_corrected_object(ude, t, z, corrected), expected)


@pytest.mark.parametrize(
    "construction",
    [c for c in CONSTRUCTIONS_UNDER_TEST if construction_factory(c)[1] != "replacement"],
)
def test_zero_network_output_gives_exactly_zero_correction(construction):
    # replacement is excluded: it discards the prior object, so link(0) is not a no-op
    ude = _make_sir_ude(construction, nn_value=0.0)
    correction = ude.evaluate_correction(TS, ZS)
    assert jnp.allclose(correction, 0.0, atol=1e-7)


@pytest.mark.parametrize("construction", CONSTRUCTIONS_UNDER_TEST)
def test_correction_labels_name_the_active_objects(construction):
    ude = _make_sir_ude(construction)
    assert ude.correction_labels == EXPECTED_LABELS[construction]
