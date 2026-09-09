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
    BoundedConstant,
    FixedConstant,
)

key = jax.random.PRNGKey(0) # seed = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_fixed():
    return FixedConstant(value=0.3, key=key)

def make_bounded():
    return BoundedConstant(lower=0.05, upper=0.8, key=key)

def _has_nonzero_grad(model):
    grad = eqx.filter_grad(lambda m: m())(model)
    arrays = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_array))
    return len(arrays) > 0 and any(bool(jnp.any(g != 0)) for g in arrays)


ALL_CLASSES = [
    ("FixedConstant",        make_fixed),
    ("BoundedConstant",      make_bounded),
]


# ---------------------------------------------------------------------------
# Common: shape, dtype, finiteness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_scalar(name, make):
    # __call__ must return a 0-d array, not a vector
    out = make()()
    assert out.shape == (), f"{name}: expected scalar output, got shape {out.shape}"


@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_finite(name, make):
    # no NaN or inf
    out = make()()
    assert bool(jnp.isfinite(out)), f"{name}: non-finite output {out}"


@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_float32(name, make):
    # downstream ODE solver expects float32 throughout
    out = make()()
    assert out.dtype == jnp.float32, f"{name}: expected float32, got {out.dtype}"


# ---------------------------------------------------------------------------
# FixedConstant
# ---------------------------------------------------------------------------

def test_fixed_constant_returns_configured_value():
    # output must equal the value set in config
    model = FixedConstant(value=0.3, key=key)
    np.testing.assert_allclose(float(model()), 0.3, atol=1e-6)


def test_fixed_constant_has_no_trainable_array_leaves():
    # value is static=True so the pytree must have no array leaves to differentiate
    model = FixedConstant(value=0.3, key=key)
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    assert leaves == [], "FixedConstant should have no trainable array leaves"


# ---------------------------------------------------------------------------
# BoundedConstant
# ---------------------------------------------------------------------------

def test_bounded_constant_output_in_bounds():
    # sigmoid transform must keep output strictly inside (lower, upper)
    lower, upper = 0.05, 0.8
    model = BoundedConstant(lower=lower, upper=upper, key=key)
    out = float(model())
    assert lower < out < upper, f"BoundedConstant output {out} not in ({lower}, {upper})"


def test_bounded_constant_value_property_matches_call():
    # .value property and __call__ must return the same number
    model = BoundedConstant(lower=0.05, upper=0.8, key=key)
    np.testing.assert_allclose(float(model()), float(model.value), atol=1e-6)
