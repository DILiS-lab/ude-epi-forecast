"""
Unit tests for src/priors/kinetic_params.py

Classes are instantiated directly
Each kinetic parameter class is tested for:
shape, dtype,finiteness, gradient flow.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest

from src.priors.kinetic_params import (
    KineticParameter)

key = jax.random.PRNGKey(0) # seed = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

lower = 0.05
upper = 1.0
value = 0.5

def make_fixed():
    return KineticParameter(lower = lower, value=value,  upper = upper,  key=key)

def make_trainable_random_init():
    return KineticParameter(lower = lower, value=value,  upper = upper,
                            trainable=True, random_init=True, key=key)

def make_trainable_fixed_init():
    return KineticParameter(lower = lower, value=value,  upper = upper,
                            trainable=True,  key=key)



def _has_nonzero_grad(model):
    grad = eqx.filter_grad(lambda m: m())(model)
    arrays = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_array))
    return len(arrays) > 0 and any(bool(jnp.any(g != 0)) for g in arrays)


ALL_CLASSES = [
    ("Fixed",                   make_fixed),
    ("TrainableRandomInit",     make_trainable_random_init),
    ("TrainableFixedInit",      make_trainable_fixed_init),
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
# Fixed (trainable=False)
# ---------------------------------------------------------------------------

def test_fixed_constant_returns_configured_value():
    # output must equal the value set in config
    model = KineticParameter(lower = lower,value=0.3,upper=upper, key=key)
    np.testing.assert_allclose(float(model()), 0.3, atol=1e-6)


def test_fixed_constant_has_no_trainable_array_leaves():
    # value is static=True so the pytree must have no array leaves to differentiate
    model = KineticParameter(lower = lower,value=0.3,upper=upper, key=key)
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    assert leaves == [], "a fixed KineticParameter should have no trainable array leaves"


# ---------------------------------------------------------------------------
# Trainable (bounded via sigmoid)
# ---------------------------------------------------------------------------

def test_bounded_constant_output_in_bounds():
    # sigmoid transform must keep output strictly inside (lower, upper)
    lower, upper = 0.05, 0.8
    model = KineticParameter(lower = lower,value=0.3,upper=upper,trainable=True, key=key)
    out = float(model())
    assert lower < out < upper, f"trainable KineticParameter output {out} not in ({lower}, {upper})"


def test_bounded_constant_value_property_matches_call():
    # .value property and __call__ must return the same number
    model = KineticParameter(lower = 0.05,value=0.8,upper=upper,trainable=True, key=key)
    np.testing.assert_allclose(float(model()), float(model.value), atol=1e-6)


# ---------------------------------------------------------------------------
# trainable flag: guard, init behavior, pytree structure
# ---------------------------------------------------------------------------

def test_trainable_rejects_invalid_bounds():
    # lower >= upper is nonsensical once the value is expected to move
    with pytest.raises(ValueError):
        KineticParameter(lower=0.5, value=0.5, upper=0.5, trainable=True, key=key)


def test_fixed_ignores_invalid_bounds():
    # bounds are inert when trainable=False, so a degenerate lower/upper must not raise
    model = KineticParameter(lower=0.5, value=0.3, upper=0.5, trainable=False, key=key)
    np.testing.assert_allclose(float(model()), 0.3, atol=1e-6)


def test_trainable_fixed_init_starts_at_value():
    # random_init=False: the initial output must equal the configured value
    model = make_trainable_fixed_init()
    np.testing.assert_allclose(float(model()), value, atol=1e-5, rtol=1e-5)


def test_trainable_fixed_init_has_gradient():
    # starting at a fixed point must not mean the parameter is untrainable
    model = make_trainable_fixed_init()
    assert _has_nonzero_grad(model)


def test_trainable_has_one_array_leaf():
    # mirrors test_fixed_constant_has_no_trainable_array_leaves
    model = make_trainable_fixed_init()
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    assert len(leaves) == 1, "trainable KineticParameter should have exactly one array leaf"


def test_random_init_is_key_dependent():
    key_a = jax.random.PRNGKey(1)
    key_b = jax.random.PRNGKey(2)
    model_a = KineticParameter(lower=lower, value=value, upper=upper,
                                trainable=True, random_init=True, key=key_a)
    model_b = KineticParameter(lower=lower, value=value, upper=upper,
                                trainable=True, random_init=True, key=key_b)
    assert float(model_a()) != float(model_b())


def test_fixed_init_is_key_independent():
    # random_init=False never reads key, so different keys must give identical init
    key_a = jax.random.PRNGKey(1)
    key_b = jax.random.PRNGKey(2)
    model_a = KineticParameter(lower=lower, value=value, upper=upper,
                                trainable=True, random_init=False, key=key_a)
    model_b = KineticParameter(lower=lower, value=value, upper=upper,
                                trainable=True, random_init=False, key=key_b)
    np.testing.assert_allclose(float(model_a()), float(model_b()), atol=1e-6)
