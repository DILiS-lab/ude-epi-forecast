"""
Unit tests for src/models/model_utils/initial_integration_condition.py

IntegrationInitialCondition: start comes back, fixed can't move, trainable gets a gradient,
random_init starts at the draw, each config guard raises.
MassConservation: N - sum(others).

Numbers are SEIR-like, in people: E0 = 50 inside (lower, upper) = (1, 1e5).
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest

from src.models.model_utils.probability_distributions import probability_distribution_factory
from src.models.model_utils.initial_integration_condition import (
    IntegrationInitialCondition, MassConservation)

key = jax.random.PRNGKey(0)

lower = 1.0
upper = 1e5
value = 50.0

# strictly inside (lower, upper)
start_dist = {"dist_type": "log_uniform", "min_value": 10.0, "max_value": 1000.0}


def make_fixed():
    return IntegrationInitialCondition(value=value, key=key)

def make_trainable():
    return IntegrationInitialCondition(value=value, lower=lower, upper=upper, trainable=True, key=key)


def _array_leaves(model):
    return jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))


# ---------------------------------------------------------------------------
# MassConservation
# ---------------------------------------------------------------------------

def test_mass_conservation_is_N_minus_others():
    # S0 = N - E0 - I0 - R0 = 1000 - 50 - 30 - 0
    S0 = MassConservation()(1000.0, jnp.array([50.0, 30.0, 0.0]))
    np.testing.assert_allclose(float(S0), 920.0)


# ---------------------------------------------------------------------------
# Fixed (trainable=False)
# ---------------------------------------------------------------------------

def test_fixed_returns_value_and_has_no_bounds():
    # fixed: the value comes back, lower / upper / raw are None
    model = make_fixed()
    np.testing.assert_allclose(float(model()), value)
    assert model.lower is None and model.upper is None and model.raw is None


def test_fixed_has_no_array_leaves():
    # no array leaves means nothing for the optimiser to update, so the value can't move
    assert _array_leaves(make_fixed()) == []


# ---------------------------------------------------------------------------
# Trainable (bounded via sigmoid)
# ---------------------------------------------------------------------------

def test_trainable_round_trip():
    # raw = logit((value - lower) / (upper - lower)), then lower + (upper - lower) * sigmoid(raw)
    # gives value back; float32 over (1, 1e5) is good to about 1e-7 relative
    np.testing.assert_allclose(float(make_trainable()()), value, rtol=1e-6)


def test_trainable_gradient_flows():
    # one array leaf (raw), and d value / d raw is non-zero at the start,
    # so the optimiser can move the initial condition
    model = make_trainable()
    grad = eqx.filter_grad(lambda m: m())(model)
    leaves = _array_leaves(grad)
    assert len(leaves) == 1
    assert bool(jnp.all(jnp.isfinite(leaves[0]))) and float(leaves[0]) != 0.0


def test_random_init_starts_at_draw():
    # with random_init the start is the draw from start_dist for this key, not value
    expected = float(probability_distribution_factory(start_dist).sample(key))
    model = IntegrationInitialCondition(value=value, lower=lower, upper=upper, trainable=True,
                                        random_init=True, start_dist=start_dist, key=key)
    np.testing.assert_allclose(float(model()), expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# Config guards: each config below must raise ValueError
# ---------------------------------------------------------------------------

BAD_CONFIGS = [
    # a compartment can't be negative
    ("negative_value",        dict(value=-1.0)),
    ("negative_dist_min",     dict(value=value, random_init=True,
                                   start_dist={"dist_type": "uniform", "min_value": -10.0, "max_value": 10.0})),
    # trainable needs both bounds, in the right order
    ("trainable_no_bounds",   dict(value=value, trainable=True)),
    ("lower_equals_upper",    dict(value=value, lower=10.0, upper=10.0, trainable=True)),
    ("lower_above_upper",     dict(value=value, lower=1e5, upper=1.0, trainable=True)),
    # on or outside a bound the logit is inf or NaN
    ("value_on_lower",        dict(value=lower, lower=lower, upper=upper, trainable=True)),
    ("value_on_upper",        dict(value=upper, lower=lower, upper=upper, trainable=True)),
    ("value_below_lower",     dict(value=0.5, lower=lower, upper=upper, trainable=True)),
    ("value_above_upper",     dict(value=2e5, lower=lower, upper=upper, trainable=True)),
    # start_dist must lie strictly inside (lower, upper)
    ("dist_below_lower",      dict(value=value, lower=lower, upper=upper, trainable=True, random_init=True,
                                   start_dist={"dist_type": "uniform", "min_value": 0.5, "max_value": 100.0})),
    ("dist_above_upper",      dict(value=value, lower=lower, upper=upper, trainable=True, random_init=True,
                                   start_dist={"dist_type": "uniform", "min_value": 10.0, "max_value": 2e5})),
    # nothing to draw from
    ("random_init_no_dist",   dict(value=value, lower=lower, upper=upper, trainable=True, random_init=True)),
]

@pytest.mark.parametrize("name, cfg", BAD_CONFIGS, ids=[n for n, _ in BAD_CONFIGS])
def test_bad_config_raises(name, cfg):
    with pytest.raises(ValueError):
        IntegrationInitialCondition(key=key, **cfg)
