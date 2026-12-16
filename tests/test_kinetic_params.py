"""
Unit tests for src/priors/kinetic_params.py

Classes are instantiated.
Each kinetic parameter class is tested for:
shape, dtype,finiteness, gradient flow.


parameterisation;
    (  lower  <  min_value  <  max_value  <  upper    )


Kinetic_Parameter initialisation
def __init__(self,
                *,
                key: jax.Array,
                value: float,
                lower: float,
                upper: float,
                trainable: bool = False,
                random_init: bool = False,
                start_dist: Mapping | None = None,
                ):
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest
from src.models.model_utils.probability_distributions import probability_distribution_factory


from src.priors.kinetic_params import (
    KineticParameter)

key = jax.random.PRNGKey(0) # seed = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

lower = 0.05
upper = 1.0
value = 0.5

# start_dist config blocks (what Hydra passes from the yaml), strictly inside (lower, upper)
start_dist = {"dist_type": "uniform", "min_value": 0.1, "max_value": 0.9}

START_DISTS = [
    {"dist_type": "uniform",     "min_value": 0.1, "max_value": 0.9},
    {"dist_type": "log_uniform", "min_value": 0.1, "max_value": 0.9},
    {"dist_type": "log_normal",  "min_value": 0.1, "max_value": 0.9, "median": 0.3, "log_std": 0.5},
]


def make_fixed():
    return KineticParameter(lower=lower, value=value, upper=upper, key=key)

def make_trainable_random_init():
    return KineticParameter(lower=lower, upper=upper,
                            trainable=True, random_init=True, key=key, start_dist=start_dist)

def make_trainable_fixed_init():
    return KineticParameter(lower=lower, value=value, upper=upper,
                            trainable=True, key=key)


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
                                trainable=True, random_init=True, key=key_a, start_dist=start_dist)
    model_b = KineticParameter(lower=lower, value=value, upper=upper,
                                trainable=True, random_init=True, key=key_b, start_dist=start_dist)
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

# dist_cfg -  the name pytest fills in
# so this basically fills in each p-dist
# the lambda function works like
# def get_dist_type(d):
#    return d["dist_type"]
# np.testing.assr
@pytest.mark.parametrize("dist_cfg", START_DISTS, ids=lambda d: d["dist_type"])
def test_random_init_starts_at_sample(dist_cfg):
    """
      With random_init, the start is the sample from start_dist for this key (not value),
    for every distribution.
    we can test this eactly because jax is fully determinded from the key
    """
    # we know exactly what value jax should make
    expected = float(probability_distribution_factory(dist_cfg).sample(key))

    #  build the value using our model
    param = KineticParameter(lower=lower, value=value, upper=upper, trainable=True,
                             random_init=True, start_dist=dist_cfg, key=key)
    np.testing.assert_allclose(float(param()), expected, rtol=1e-5)


# the values must be well ordered
BAD_ORDERINGS = [
    ("min_below_lower", {"dist_type": "uniform", "min_value": 0.01, "max_value": 0.9}),  # min_value < lower
    ("max_above_upper", {"dist_type": "uniform", "min_value": 0.1,  "max_value": 1.5}),  # max_value > upper
    ("min_above_max",   {"dist_type": "uniform", "min_value": 0.9,  "max_value": 0.1}),  # min_value > max_value
]

@pytest.mark.parametrize("name, bad_cfg", BAD_ORDERINGS, ids=[n for n, _ in BAD_ORDERINGS])
def test_wrong_ordering_raises(name, bad_cfg):
    """
    Just tests that the kinetic para class the bounds in the wrong order
    """
    with pytest.raises(ValueError):
        KineticParameter(lower=lower, value=value, upper=upper, trainable=True,
                         random_init=True, start_dist=bad_cfg, key=key)

def test_random_init_without_start_dist_raises():
    """random_init=True needs a start_dist to sample from."""
    with pytest.raises(ValueError):
        KineticParameter(lower=lower, upper=upper, trainable=True,
                         random_init=True, key=key)

def test_random_init_non_trainable_raises():
    """random_init=True needs trainable=True: a fixed value drawn per start is not allowed."""
    with pytest.raises(ValueError, match="needs trainable"):
        KineticParameter(lower=lower, upper=upper, trainable=False,
                         random_init=True, start_dist=start_dist, key=key)


# on a bound or outside it (lower = 0.05, upper = 1.0); each would give an inf or NaN raw
@pytest.mark.parametrize("bad_value", [1.5, 1.0, 0.05, 0.01])
def test_trainable_value_outside_bounds_raises(bad_value):
    """A trainable fixed start must lie strictly inside (lower, upper)."""
    with pytest.raises(ValueError):
        KineticParameter(lower=lower, value=bad_value, upper=upper, trainable=True, key=key)



def test_fixed_init_without_value_raises():
    """
    random_init = False -> deterministic start
    must have value
    """
    with pytest.raises(ValueError):
        KineticParameter(lower=lower, upper=upper, key=key)