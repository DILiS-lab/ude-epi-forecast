"""
Tests for the stored record of a UDE's correction.

post_run_analysis saves
- base_values_traj (evaluate_base_values)
- correction_traj  (evaluate_correction)
for every run. Evaluation, plotting and aggregation rely on

    base + correction == the object the integrator actually used

The check here is against physical_rhs itself, and against ude_diagnostics,
which must report the same correction.

The UDE is built directly (bypassing __init__, which needs hydra configs
unrelated to these methods), with local constant stand-ins for the kinetic
parameters and the network.
"""
import itertools

import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from src.data.data_structures import SeriesData
from src.models.ude import UDE
from src.models.model_utils.model_diagnostics import ude_diagnostics
from src.priors.sir import PriorSir


class ConstantKineticPara(eqx.Module):
    value: jnp.ndarray

    def __call__(self):
        return jnp.asarray(self.value)


class ConstantNN(eqx.Module):
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


# SIR: processes (incidence, recovery), kinetic params (beta, gamma), states (S, I, R).
# alpha activates index 0 at each level.
ALPHA = {
    "process":   [1.0, 0.0],
    "parameter": [1.0, 0.0],
    "deriv":     [1.0, 0.0, 0.0],
}
EXPECTED_LABELS = {
    "process":   ("process_0",),
    "parameter": ("beta",),
    "deriv":     ("S",),
}
# diagnostics key prefix for the active index at each level
DIAG_PREFIX = {
    "process":   "flow_0",
    "parameter": "parameter_beta",
    "deriv":     "deriv_S",
}
INTERACTION_TYPES = ("perturbative", "gating", "additive", "replacement")
CASES = list(itertools.product(ALPHA, INTERACTION_TYPES))

TS = jnp.array([0.0, 0.5])
ZS = jnp.array([[0.7, 0.2, 0.1],
                [0.6, 0.25, 0.15]])


def _make_sir_ude(level, itype, nn_value=0.3):
    prior = PriorSir(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(jnp.asarray(0.5)),
        gamma=ConstantKineticPara(jnp.asarray(0.2)),
    )
    alpha = ALPHA[level]
    active_idx = tuple(i for i, a in enumerate(alpha) if abs(a) > 1e-12)
    active_alpha = tuple(alpha[i] for i in active_idx)
    nn_raw = tuple(ConstantNN(jnp.asarray(nn_value)) for _ in active_idx)

    ude = object.__new__(UDE)
    for name, val in [
        ("prior", prior),
        ("N", 1.0),
        ("t_scale", 1.0),
        ("transform", None),
        ("nn_raw", nn_raw),
        ("active_idx", active_idx),
        ("active_alpha", active_alpha),
        ("interaction_level", level),
        ("interaction_type", itype),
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
    if ude.interaction_level == "process":
        return jnp.stack(list(prior.base_flows(t, z)))
    return prior.derivs(t, z)


def _rhs_from_corrected_object(ude, t, z, corrected):
    """Assemble dz/dt from a corrected object the same way each level does."""
    prior = ude.prior
    if ude.interaction_level == "parameter":
        flows = prior.base_flows(t, z, None, kinetic=tuple(corrected))
        return prior.rhs(t, z, None, *flows)
    if ude.interaction_level == "process":
        return prior.rhs(t, z, None, *corrected)
    return corrected


@pytest.mark.parametrize("level, itype", CASES)
def test_base_values_are_the_uncorrected_prior_object(level, itype):
    ude = _make_sir_ude(level, itype)
    base = ude.evaluate_base_values(TS, ZS)
    for k, (t, z) in enumerate(zip(TS, ZS)):
        obj = _uncorrected_object(ude, t, z)
        expected = jnp.stack([obj[i] for i in ude.active_idx])
        assert jnp.allclose(base[k], expected)


@pytest.mark.parametrize("level, itype", CASES)
def test_base_plus_correction_reproduces_the_integrated_vector_field(level, itype):
    ude = _make_sir_ude(level, itype)
    base = ude.evaluate_base_values(TS, ZS)
    correction = ude.evaluate_correction(TS, ZS)
    for k, (t, z) in enumerate(zip(TS, ZS)):
        corrected = _uncorrected_object(ude, t, z)
        for col, i in enumerate(ude.active_idx):
            corrected = corrected.at[i].set(base[k, col] + correction[k, col])
        expected = ude.physical_rhs(t, z)
        assert jnp.allclose(_rhs_from_corrected_object(ude, t, z, corrected), expected)


@pytest.mark.parametrize("level, itype",
                         [c for c in CASES if c[1] in ("perturbative", "additive")])
def test_zero_network_output_gives_exactly_zero_correction(level, itype):
    # gating and replacement are excluded: obj*0 and a replacement by 0 are not no-ops
    ude = _make_sir_ude(level, itype, nn_value=0.0)
    correction = ude.evaluate_correction(TS, ZS)
    assert jnp.allclose(correction, 0.0, atol=1e-7)


@pytest.mark.parametrize("level, itype", CASES)
def test_evaluate_nn_output_is_the_network_output(level, itype):
    ude = _make_sir_ude(level, itype, nn_value=0.3)
    assert jnp.allclose(ude.evaluate_nn_output(TS, ZS), 0.3)


@pytest.mark.parametrize("level, itype", CASES)
def test_correction_labels_name_the_active_objects(level, itype):
    ude = _make_sir_ude(level, itype)
    assert ude.correction_labels == EXPECTED_LABELS[level]


@pytest.mark.parametrize("level, itype", CASES)
def test_diagnostics_report_the_stored_correction(level, itype):
    """ude_diagnostics' base/total/delta agree with evaluate_base_values and
    evaluate_correction, so the plots and the saved arrays describe the same
    correction."""
    ude = _make_sir_ude(level, itype)
    model_input = SeriesData(ts=TS, y=jnp.zeros_like(TS))
    diags = ude_diagnostics(ude, model_input=model_input, zs=ZS)

    base = ude.evaluate_base_values(TS, ZS)[:, 0]
    correction = ude.evaluate_correction(TS, ZS)[:, 0]
    prefix = DIAG_PREFIX[level]
    base_key = f"{prefix}_prior" if level == "deriv" else f"{prefix}_base"

    assert jnp.allclose(diags[base_key], base)
    assert jnp.allclose(diags[f"{prefix}_delta"], correction)
    assert jnp.allclose(diags[f"{prefix}_total"], base + correction)
