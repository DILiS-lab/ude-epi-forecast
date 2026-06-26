"""
Unit tests for src/priors/kinetic_params.py

Classes are instantiated directly
Each kinetic parameter class is tested for:
shape,dtype,finiteness, gradient flow.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest

from src.priors.kinetic_params import (
    BoundedBelowConstant,
    BoundedConstant,
    FixedConstant,
    GeneralizedLogistic,
    LockdownBeta,
    MLPKinetic,
)

key = jax.random.PRNGKey(0) # seed = 0
time_values = [jnp.array(0.0), jnp.array(0.5), jnp.array(1.0)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_fixed():
    return FixedConstant(value=0.3, t_scale=1.0, key=key)

def make_bounded():
    return BoundedConstant(lower=0.05, upper=0.8, t_scale=1.0, key=key)

def make_bounded_below():
    return BoundedBelowConstant(t_scale=1.0, key=key)

def make_gen_logistic():
    return GeneralizedLogistic(t_scale=1.0, key=key)

def make_mlp_kinetic():
    return MLPKinetic(lower=0.05, upper=2.0, t_scale=1.0, key=key)

def make_lockdown():
    return LockdownBeta(lockdown_index=50.0, lower=0.05, upper=2.0, t_scale=1.0, key=key)

def _has_nonzero_grad(model):
    grad = eqx.filter_grad(lambda m: m(jnp.array(0.5)))(model)
    arrays = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_array))
    return len(arrays) > 0 and any(bool(jnp.any(g != 0)) for g in arrays)


ALL_CLASSES = [
    ("FixedConstant",        make_fixed),
    ("BoundedConstant",      make_bounded),
    ("BoundedBelowConstant", make_bounded_below),
    ("GeneralizedLogistic",  make_gen_logistic),
    ("MLPKinetic",           make_mlp_kinetic),
    ("LockdownBeta",         make_lockdown),
]

TRAINABLE_CLASSES = [
    ("BoundedConstant",      make_bounded),
    ("BoundedBelowConstant", make_bounded_below),
    ("GeneralizedLogistic",  make_gen_logistic),
    ("MLPKinetic",           make_mlp_kinetic),
    ("LockdownBeta",         make_lockdown),
]


# ---------------------------------------------------------------------------
# Common: shape, dtype, finiteness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_scalar(name, make):
    # __call__ must return a 0-d array, not a vector
    out = make()(jnp.array(0.5))
    assert out.shape == (), f"{name}: expected scalar output, got shape {out.shape}"


@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_finite(name, make):
    # no NaN or inf at t = 0, 0.5, 1
    model = make()
    for t in time_values:
        out = model(t)
        assert bool(jnp.isfinite(out)), f"{name}: non-finite output {out} at t={t}"


@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_float32(name, make):
    # downstream ODE solver expects float32 throughout
    out = make()(jnp.array(0.5))
    assert out.dtype == jnp.float32, f"{name}: expected float32, got {out.dtype}"


# ---------------------------------------------------------------------------
# Trainable classes: gradients must flow
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, make", TRAINABLE_CLASSES)
def test_gradients_flow(name, make):
    # autodiff must reach at least one internal parameter
    assert _has_nonzero_grad(make()), f"{name}: no non-zero gradient found"


# ---------------------------------------------------------------------------
# FixedConstant
# ---------------------------------------------------------------------------

def test_fixed_constant_returns_configured_value():
    # output must equal the value set in config, regardless of t
    model = FixedConstant(value=0.3, t_scale=1.0, key=key)
    for t in time_values:
        np.testing.assert_allclose(float(model(t)), 0.3, atol=1e-6)


def test_fixed_constant_has_no_trainable_array_leaves():
    # value is static=True so the pytree must have no array leaves to differentiate
    model = FixedConstant(value=0.3, t_scale=1.0, key=key)
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    assert leaves == [], "FixedConstant should have no trainable array leaves"


# ---------------------------------------------------------------------------
# BoundedConstant
# ---------------------------------------------------------------------------

def test_bounded_constant_output_in_bounds():
    # sigmoid transform must keep output strictly inside (lower, upper)
    lower, upper = 0.05, 0.8
    model = BoundedConstant(lower=lower, upper=upper, t_scale=1.0, key=key)
    out = float(model(jnp.array(0.0)))
    assert lower < out < upper, f"BoundedConstant output {out} not in ({lower}, {upper})"


def test_bounded_constant_value_property_matches_call():
    # .value property and __call__ must return the same number
    model = BoundedConstant(lower=0.05, upper=0.8, t_scale=1.0, key=key)
    np.testing.assert_allclose(float(model(jnp.array(0.0))), float(model.value), atol=1e-6)


# ---------------------------------------------------------------------------
# BoundedBelowConstant
# ---------------------------------------------------------------------------

def test_bounded_below_constant_output_positive():
    # softplus transform must guarantee output > 0 for any raw value
    model = BoundedBelowConstant(t_scale=1.0, key=key)
    for t in time_values:
        assert float(model(t)) > 0.0, "BoundedBelowConstant output must be positive"


# ---------------------------------------------------------------------------
# GeneralizedLogistic
# ---------------------------------------------------------------------------

def test_generalized_logistic_output_positive():
    # K > 0 and exp term > 0 so the curve must always be positive
    model = GeneralizedLogistic(t_scale=1.0, key=key)
    for t in time_values:
        out = float(model(t))
        assert out > 0.0, f"GeneralizedLogistic output {out} not positive at t={t}"


def test_generalized_logistic_properties_positive():
    # constrained properties use softplus/sigmoid so must be positive
    model = GeneralizedLogistic(t_scale=1.0, key=key)
    assert float(model.K) > 0
    assert float(model.B) > 0
    assert float(model.Q) > 0
    assert float(model.v) > 0


# ---------------------------------------------------------------------------
# MLPKinetic
# ---------------------------------------------------------------------------

def test_mlp_kinetic_output_in_bounds():
    # sigmoid output layer must keep predictions inside (lower, upper)
    lower, upper = 0.05, 2.0
    model = MLPKinetic(lower=lower, upper=upper, t_scale=1.0, key=key)
    for t in time_values:
        out = float(model(t))
        assert lower < out < upper, f"MLPKinetic output {out} not in ({lower}, {upper})"
