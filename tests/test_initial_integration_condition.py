"""
Unit tests for src/models/model_utils/initial_integration_condition.py

Numbers are SEIR-like, in people: E0 = 50 inside (lower, upper) = (1, 1e5).

Tests:
1. MassConservation returns N - sum(others)
2. fixed: the value comes back, lower / upper / raw are None
3. fixed: no array leaves, so the optimiser can't move it
4. trainable: the start comes back through logit -> sigmoid (round trip)
5. trainable: one array leaf (raw) with a finite, non-zero gradient
6. random_init: the start is the draw from start_dist for this key and lies inside it, for each seed
   in SEEDS; different seeds give different starts; without random_init the seed is ignored
7. each bad config raises (negative values, missing / wrong bounds, start on or outside a bound,
   start_dist outside the bounds, random_init without start_dist)
8. check_z0_config: a good SEIR block passes
9. check_z0_config: each bad block raises (missing / extra key, no / two MassConservation,
   repeated state name, an upper or a draw that could make S0 negative)
10. assemble_z0: the order follows state_names, whatever the dict order or where the mass entry is
    (SI, IS, SEIR, SEIS)
11. assemble_z0: values are scaled people -> model units, N isn't
12. assemble_z0: the gradient of S0 with respect to E's and I's raw is negative (mass conservation)
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest

from src.models.model_utils.probability_distributions import probability_distribution_factory
from src.models.model_utils.initial_integration_condition import (
    IntegrationInitialCondition, MassConservation, check_z0_config, assemble_z0)

# one seed, one key for every test: jax is fully determined by the key, so draws are repeatable
SEED = 0
key = jax.random.PRNGKey(SEED)

# seeds for the tests where the key matters (random_init); every other test ignores the key
SEEDS = [0, 1, 2]

# shared numbers for the single-compartment tests (people)
# value strictly inside (lower, upper), otherwise the logit in __init__ is inf / NaN
lower = 1.0
upper = 1e5
value = 50.0

# random start range, also strictly inside (lower, upper)
start_dist = {"dist_type": "log_uniform", "min_value": 10.0, "max_value": 1000.0}


# the two plain cases: fixed (no bounds needed) and trainable (bounds needed)
def make_fixed():
    return IntegrationInitialCondition(value=value, key=key)

def make_trainable():
    return IntegrationInitialCondition(value=value, lower=lower, upper=upper, trainable=True, key=key)


# the arrays inside an equinox module = what the optimiser can update
# (static fields like fixed_value, lower, upper are not arrays, so they're left out)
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
    # filter_grad: gradient of the value with respect to every array in the module
    grad = eqx.filter_grad(lambda m: m())(model)
    leaves = _array_leaves(grad)
    # exactly one: raw. finite and non-zero: the sigmoid isn't saturated at the start
    assert len(leaves) == 1
    assert bool(jnp.all(jnp.isfinite(leaves[0]))) and float(leaves[0]) != 0.0


@pytest.mark.parametrize("seed", SEEDS)
def test_random_init_starts_at_draw(seed):
    # with random_init the start is the draw from start_dist for this key, not value
    # same key -> same draw, so we can work out the expected start exactly
    seed_key = jax.random.PRNGKey(seed)
    expected = float(probability_distribution_factory(start_dist).sample(seed_key))
    model = IntegrationInitialCondition(value=value, lower=lower, upper=upper, trainable=True,
                                        random_init=True, start_dist=start_dist, key=seed_key)
    np.testing.assert_allclose(float(model()), expected, rtol=1e-6)
    # and the draw is a real start: inside start_dist, so inside (lower, upper)
    assert start_dist["min_value"] <= float(model()) < start_dist["max_value"]


def test_random_init_differs_between_seeds():
    # a different seed must give a different start, otherwise a multistart would repeat one start
    starts = [float(IntegrationInitialCondition(value=value, lower=lower, upper=upper, trainable=True,
                                                random_init=True, start_dist=start_dist,
                                                key=jax.random.PRNGKey(seed))())
              for seed in SEEDS]
    assert len(set(starts)) == len(SEEDS)


def test_start_without_random_init_ignores_the_seed():
    # random_init: false never reads the key, so every seed gives the configured value
    starts = [float(IntegrationInitialCondition(value=value, lower=lower, upper=upper, trainable=True,
                                                key=jax.random.PRNGKey(seed))())
              for seed in SEEDS]
    np.testing.assert_allclose(starts, value, rtol=1e-6)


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

# ids: the names show up in the pytest output, so a failure says which config
@pytest.mark.parametrize("name, cfg", BAD_CONFIGS, ids=[n for n, _ in BAD_CONFIGS])
def test_bad_config_raises(name, cfg):
    with pytest.raises(ValueError):
        IntegrationInitialCondition(key=key, **cfg)


# ---------------------------------------------------------------------------
# check_z0_config and assemble_z0: a z0 block = {name: initial condition}
# ---------------------------------------------------------------------------

# short builders so the blocks below read like the yaml
def fixed(v):
    return IntegrationInitialCondition(value=v, key=key)

# upper 400: two of these (E, I) reach at most 800, under N = 1000,
# so a block of them passes the "S0 can't go negative" check on its own
def trainable(v, up=400.0):
    return IntegrationInitialCondition(value=v, lower=1.0, upper=up, trainable=True, key=key)

# what PriorSeir.state_names returns
SEIR = ("S", "E", "I", "R")

# a good SEIR block, built fresh each call (the bad blocks below copy it and change one entry)
def seir_block():
    # dict deliberately not in state order, mass entry not first
    return {"I": trainable(30.0), "R": fixed(0.0), "S": MassConservation(), "E": trainable(50.0)}


def test_good_block_passes_check():
    # E, I can each reach 400, so the others are at most 800 < N
    check_z0_config(seir_block(), SEIR, 1000.0)


# each block below must raise; N = 1000 people
BAD_BLOCKS = [
    # a compartment of the prior missing from the block (SIR block on a SEIR prior)
    ("missing_key",   {"S": MassConservation(), "I": fixed(30.0), "R": fixed(0.0)}, SEIR),
    # a key the prior doesn't have, e.g. S0 instead of S
    ("extra_key",     {**seir_block(), "S0": fixed(0.0)}, SEIR),
    # nothing makes the total N
    ("no_mass",       {"S": fixed(900.0), "E": fixed(50.0), "I": fixed(30.0), "R": fixed(0.0)}, SEIR),
    # two of them: each would need the other
    ("two_mass",      {**seir_block(), "R": MassConservation()}, SEIR),
    # the dict keys can't repeat, so a repeated state name would lose a compartment
    ("repeated_name", seir_block(), ("S", "E", "I", "I", "R")),
    # the start (40 + 30) is fine, but E may train up to 999: S0 could go negative
    ("upper_too_big", {**seir_block(), "E": trainable(40.0, up=999.0)}, SEIR),
    # random_init draws up to max_value 990, not trainable, plus I up to 400: S0 could go negative
    ("draw_too_big",  {**seir_block(), "E": IntegrationInitialCondition(
        value=50.0, random_init=True, key=key,
        start_dist={"dist_type": "uniform", "min_value": 10.0, "max_value": 990.0})}, SEIR),
]

# each case changes one thing from the good block, so it raises for that reason only
# (checked by printing the messages: each names its own problem)
@pytest.mark.parametrize("name, block, state_names", BAD_BLOCKS, ids=[n for n, _, _ in BAD_BLOCKS])
def test_bad_block_raises(name, block, state_names):
    with pytest.raises(ValueError):
        check_z0_config(block, state_names, 1000.0)


# the order comes from state_names whatever the dict order and wherever the mass entry is
# z[i] must be state_names[i]: derivs / base_flows unpack z by position
# (SI / SEIS have no R; IS puts the mass entry last, which no prior does, but nothing should assume S first)
ORDER_CASES = [
    # (state_names, block, expected in state_names order), N = 1000, people (scale 1)
    (("S", "I"),           {"I": fixed(30.0), "S": MassConservation()},          [970.0, 30.0]),
    (("I", "S"),           {"S": MassConservation(), "I": fixed(30.0)},          [30.0, 970.0]),
    (SEIR,                 {"I": fixed(30.0), "R": fixed(5.0), "S": MassConservation(), "E": fixed(50.0)},
                           [915.0, 50.0, 30.0, 5.0]),
    (("S", "E", "I"),      {"E": fixed(50.0), "I": fixed(30.0), "S": MassConservation()},
                           [920.0, 50.0, 30.0]),
]

@pytest.mark.parametrize("state_names, block, expected", ORDER_CASES,
                         ids=["SI", "IS_mass_last", "SEIR", "SEIS"])
def test_assemble_follows_state_names(state_names, block, expected):
    # scale 1: identity scaler, so model units = people
    z0 = assemble_z0(block, state_names, 1000.0, 1.0)
    np.testing.assert_allclose(np.asarray(z0), expected, rtol=1e-6)


def test_assemble_scales_values_not_N():
    """
    Values are people and get multiplied by scale; N is already in model units, so S0 = N - sum
    is taken after scaling. Max scaler with max_val 100: N_model = 10, scale = 0.01.
    """
    # population 1000 people / max_val 100 -> N_model = 10; E0 = 50 -> 0.5, I0 = 30 -> 0.3
    z0 = assemble_z0(seir_block(), SEIR, 10.0, 0.01)
    # S0 = 10 - (0.5 + 0.3 + 0), not 1000 - 80 scaled twice
    np.testing.assert_allclose(np.asarray(z0), [9.2, 0.5, 0.3, 0.0], rtol=1e-5)


def test_mass_compartment_moves_against_the_others():
    """
    S0 = N - E0 - I0, so pushing E's raw up must push S0 down: the gradient of S0
    reaches E through the mass conservation, with opposite sign to dE0/draw.
    """
    block = seir_block()
    # [0] is S0 (S is first in SEIR): gradient of S0 with respect to every raw in the block
    grad = eqx.filter_grad(lambda b: assemble_z0(b, SEIR, 1000.0, 1.0)[0])(block)
    # dE0/draw > 0 (sigmoid is increasing), dS0/dE0 = -1, so dS0/draw < 0; same for I
    assert float(grad["E"].raw) < 0.0
    assert float(grad["I"].raw) < 0.0
