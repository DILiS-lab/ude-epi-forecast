"""
Tests for src/models/model_utils/initial_integration_condition.py: the new z0 path

Part 1, unit tests: the classes and functions on their own, no prior, no config.
Numbers are SEIR-like, in people: E0 = 50 inside (lower, upper) = (1, 1e5).

1. MassConservation returns N - sum(others)
2. fixed: the value comes back, lower / upper / raw are None
3. fixed: no array leaves, so the optimiser can't move it
4. trainable: the start comes back through logit -> sigmoid (round trip)
5. trainable: one array leaf (raw) with a finite, non-zero gradient
6. random_init: the start is the draw from start_dist for this key and lies inside it, for each seed
   in SEEDS; different seeds give different starts; without random_init the seed is ignored
7. each bad config raises (negative values, missing / wrong bounds, start on or outside a bound,
   start_dist outside the bounds, random_init without start_dist, unbounded without scale,
   scale with bounds or on a fixed start)
8. check_z0_config: a good SEIR block passes
9. check_z0_config: each bad block raises (missing / extra key, two MassConservation,
   repeated state name, an upper or a draw that could make S0 negative, an unbounded entry
   beside MassConservation)
10. assemble_z0: the order follows state_names, whatever the dict order or where the mass entry is
    (SI, IS, SEIR, SEIS)
11. assemble_z0: values are scaled people -> model units, N isn't
12. assemble_z0: the gradient of S0 with respect to E's and I's raw is negative (mass conservation)
13. check_z0_mass_conservation raises for process and parameter corrections, skips derivative ones
14. check_z0_mass_conservation passes float32 rounding at COVID's N = 8.3e7
15. no MassConservation declared (NODE): check_z0_config accepts the block and skips the sum < N
    check; a MassConservation entry with no other entry raises
16. no MassConservation declared: assemble_z0 returns the scaled values in state_names order,
    no second pass
17. unbounded (trainable, no lower / upper): the start comes back as scale * raw, and
    d value / d raw = scale, so scale sets the step size

Part 2, in a built model: built from the real configs the way main.py builds a run.
  old path: init_strategy + z0_constraint      (priors=sir)
  new path: z0 config block                    (priors=sir_z0_new)
Data: sir_synthetic (simbaML SIR, N = 1010, I0 = 10, max scaler), pure SIR ODE predicting I,
so there is no NN and only z0 and the kinetic parameters are in the model.

18. the new path starts from the same z0 as the old path, for each seed in SEEDS
19. a fixed I0 = 10 people comes back as 10 people (S0 = 1000, R0 = 0) through the max scaler
20. the training loss gradient reaches the trainable I0; the mass-conservation S has no parameters
21. both z0 blocks given raises
22. no z0 block given raises
23. a z0_constraint that doesn't sum to N ('positive') raises in a pure prior model
24. a SIR z0 block without MassConservation that doesn't sum to N raises in a pure prior model
25. NODE (architecture=mlp, data=covid_counts_max): value: first_obs gives z0 = the first training
    observation in people, a number in value is kept, and the z0 doesn't sum to any N
26. NODE: scale: max_obs gives scale = the training max in people
27. NODE: a start at 0 trains: one Adam step on the loss moves x0 by lr * max_obs
28. value: first_obs or scale: max_obs on a UDE raises
"""
from pathlib import Path
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import optax
import pytest
from hydra import initialize_config_dir, compose

from src.utils.config_resolvers import register_config_resolvers
from src.data import load_preprocess, build_exp_data
from src.models.model_builder import build_model
from src.models.model_utils.probability_distributions import probability_distribution_factory
from src.models.model_utils.initial_integration_condition import (
    IntegrationInitialCondition, MassConservation, check_z0_config, assemble_z0,
    check_z0_mass_conservation)

# one seed, one key for every test: jax is fully determined by the key, so draws are repeatable
SEED = 0
key = jax.random.PRNGKey(SEED)

# seeds for the tests where the key matters (random_init, old vs new start); the rest ignore the key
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
    model = IntegrationInitialCondition(lower=lower, upper=upper, trainable=True,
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
# Trainable without bounds (NODE latent): value = scale * raw
# ---------------------------------------------------------------------------

def test_unbounded_value_and_step_size():
    """
    The start comes back, also at 0 (a NODE's y[0] can be 0), and d value / d raw = scale.
    Adam moves raw by about lr per step, so this is what makes the step lr * scale in people.
    """
    for start in [0.0, 33.0]:
        ic = IntegrationInitialCondition(value=start, trainable=True, scale=5487.0, key=key)
        np.testing.assert_allclose(float(ic()), start, rtol=1e-6)
        assert ic.lower is None and ic.upper is None
        grad = eqx.filter_grad(lambda m: m())(ic)
        np.testing.assert_allclose(float(grad.raw), 5487.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# Config guards: each config below must raise ValueError
# ---------------------------------------------------------------------------

BAD_CONFIGS = [
    # without random_init the start is value, so it must be given
    ("no_value",              dict()),
    # a compartment can't be negative
    ("negative_value",        dict(value=-1.0)),
    ("negative_dist_min",     dict(value=value, random_init=True,
                                   start_dist={"dist_type": "uniform", "min_value": -10.0, "max_value": 10.0})),
    # trainable needs both bounds or neither, in the right order
    ("only_lower",            dict(value=value, lower=lower, trainable=True)),
    ("lower_equals_upper",    dict(value=value, lower=10.0, upper=10.0, trainable=True)),
    ("lower_above_upper",     dict(value=value, lower=1e5, upper=1.0, trainable=True)),
    # without bounds the step size comes from scale: it must be given, and only there
    ("unbounded_no_scale",    dict(value=value, trainable=True)),
    ("unbounded_zero_scale",  dict(value=value, trainable=True, scale=0.0)),
    ("scale_with_bounds",     dict(value=value, lower=lower, upper=upper, trainable=True, scale=10.0)),
    ("scale_on_fixed",        dict(value=value, scale=10.0)),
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
    # no upper bound: E could train past N, so S0 could go negative
    ("unbounded_beside_mass", {**seir_block(), "E": IntegrationInitialCondition(
        value=50.0, trainable=True, scale=100.0, key=key)}, SEIR),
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


# no MassConservation declared, e.g. the NODE: one state, no population, nothing is conserved
def test_check_without_mass_conservation():
    # 5000 people is far above N = 1000: with nothing conserved there is no sum < N check
    check_z0_config({"x": fixed(5000.0)}, ("x",), 1000.0)


def test_mass_conservation_alone_raises():
    # N - sum(rest) needs a rest: a block whose only entry is MassConservation can't be built
    with pytest.raises(ValueError, match="the only z0 entry"):
        check_z0_config({"x": MassConservation()}, ("x",), 1000.0)


def test_assemble_without_mass_conservation_scales_values_in_order():
    # two compartments, dict not in state order; scale 0.01 (max_val 100), N is not used
    block = {"b": fixed(30.0), "a": fixed(50.0)}
    z0 = assemble_z0(block, ("a", "b"), 10.0, 0.01)
    np.testing.assert_allclose(np.asarray(z0), [0.5, 0.3], rtol=1e-6)


# ---------------------------------------------------------------------------
# check_z0_mass_conservation: z0 must sum to N unless the NN corrects the derivatives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level, raises", [("process", True), ("parameter", True), ("deriv", False)])
def test_mass_check_only_skips_derivative_corrections(level, raises):
    """
    z0 = (900, 50, 30) sums to 980, N = 1000. Process and parameter corrections conserve the
    total, so this must raise; a derivative correction doesn't, so it must pass.
    """
    z0 = jnp.array([900.0, 50.0, 30.0])
    if raises:
        with pytest.raises(ValueError):
            check_z0_mass_conservation(z0, 1000.0, level)
    else:
        check_z0_mass_conservation(z0, 1000.0, level)


def test_mass_check_tolerates_float32_rounding():
    """N = 8.3e7 (COVID) in float32: S0 = N - rest is off by a few people; that must pass."""
    N = 83166710.0
    z0 = jnp.array([N - 36.81 - 18.71, 36.81, 18.71, 0.0], dtype=jnp.float32)
    check_z0_mass_conservation(z0, N, "process")


# ===========================================================================
# Part 2: in a built model
# ===========================================================================

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
SIR_SYNTHETIC = ["data=sir_synthetic", "architecture=pure_prior_state"]

register_config_resolvers()


def build(overrides: list[str], seed: int = SEED):
    """Compose the config with these overrides and build the untrained model and its data."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose("config", overrides=overrides)
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = build_model(cfg, exp_data=exp_data, key=jax.random.PRNGKey(seed), kinetic_start={}, z0_start={})
    return model, exp_data


# ---------------------------------------------------------------------------
# new path reproduces the old one
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_new_path_starts_where_old_path_starts(seed):
    """
    sir_z0_new draws I0 from the same distribution as the old constructor (sir_rand) with the
    same key, so for every seed both models must start from the same z0, in model units
    (max scaler). Catches a wrong key handout, a wrong people -> model units conversion or
    a wrong compartment order.
    """
    old, _ = build(["priors=sir", *SIR_SYNTHETIC], seed)
    new, _ = build(["priors=sir_z0_new", *SIR_SYNTHETIC], seed)
    np.testing.assert_allclose(np.asarray(new.z0), np.asarray(old.z0), rtol=1e-5)


def test_fixed_start_in_people_comes_back_in_people():
    """
    A fixed I0 = 10 people must be I0 = 10 people when z0 is mapped back to data units,
    with S0 = N - 10 and R0 = 0: the max scaler divides on the way in and multiplies back.
    """
    model, exp_data = build(["priors=sir_z0_new", *SIR_SYNTHETIC,
                             "priors.z0.I.random_init=false", "priors.z0.I.value=10"])
    z0_people = np.asarray(exp_data.target_scaler.inverse_transform(model.z0))
    np.testing.assert_allclose(z0_people, [1000.0, 10.0, 0.0], rtol=1e-5)


def test_loss_gradient_reaches_the_new_z0():
    """
    Training must be able to move z0: the gradient of a prediction loss with respect to the
    trainable I0 is finite and non-zero. The mass-conservation entry S has no parameters.
    """
    model, exp_data = build(["priors=sir_z0_new", *SIR_SYNTHETIC])
    data = exp_data.training

    def loss(m):
        return jnp.mean((m(model_input=data) - data.y.squeeze()) ** 2)

    grad = eqx.filter_grad(loss)(model)
    g_I = grad.z0_params["I"].raw
    assert bool(jnp.isfinite(g_I)) and float(g_I) != 0.0
    assert jax.tree_util.tree_leaves(eqx.filter(model.z0_params["S"], eqx.is_array)) == []


# ---------------------------------------------------------------------------
# exactly one z0 path
# ---------------------------------------------------------------------------

def test_both_z0_blocks_raise():
    """seir_initial_integration_cond has both blocks; left in, the model can't tell which to use."""
    with pytest.raises(ValueError, match="not both"):
        build(["priors=seir_initial_integration_cond"])


def test_no_z0_block_raises():
    """The old block set to null and no z0 block: nothing builds z0."""
    with pytest.raises(ValueError, match="no z0"):
        build(["priors=sir", *SIR_SYNTHETIC, "priors.init_strategy=null", "priors.z0_constraint=null"])


def test_non_conserving_z0_constraint_raises_in_a_conserving_model():
    """
    The 'positive' constraint gives a z0 that doesn't sum to N. With a pure prior
    (interaction_level 'process') the total stays at its start, so the run would model a
    different population: the build must refuse it.
    """
    with pytest.raises(ValueError, match="must sum to N"):
        build(["priors=sir", *SIR_SYNTHETIC, "priors.z0_constraint=positive"])


def test_compartment_block_without_mass_conservation_raises():
    """
    A z0 block without MassConservation passes check_z0_config (nothing declared conserved),
    so a compartment model that forgets it is caught at the UDE build instead: with S fixed at
    500 the SIR z0 doesn't sum to N = 1010, and a pure prior keeps the total at its start.
    """
    with pytest.raises(ValueError, match="must sum to N"):
        build(["priors=sir_z0_new", *SIR_SYNTHETIC,
               "priors.z0.S._target_=src.models.model_utils.initial_integration_condition.IntegrationInitialCondition",
               "+priors.z0.S.value=500"])


# ---------------------------------------------------------------------------
# NODE on the z0 path: value: first_obs, scale: max_obs
# ---------------------------------------------------------------------------

NODE_Z0 = ["architecture=mlp", "data=covid_counts_max"]


def test_first_obs_starts_at_the_first_observation():
    """
    value: first_obs must give z0 = y[0] of the training data, in people. Through the max scaler
    that is y[0] * max_val, so a missing inverse_transform would give 0.006 instead of 33.
    The NODE has one state and no mass conservation, so nothing sums to N.
    """
    model, exp_data = build(NODE_Z0)
    y0_model_units = float(exp_data.training.y.ravel()[0])
    z0_people = np.asarray(exp_data.target_scaler.inverse_transform(model.z0))
    assert z0_people.shape == (1,)
    np.testing.assert_allclose(z0_people[0], exp_data.target_scaler.inverse_transform(y0_model_units), rtol=1e-5)
    assert z0_people[0] > 1.0   # people, not model units (<= 1 with the max scaler)


def test_number_in_value_is_kept_for_a_node():
    """Only the word first_obs is replaced: a number in value is the start, in people."""
    model, exp_data = build([*NODE_Z0, "architecture.model.z0_cfg.x.value=50"])
    z0_people = np.asarray(exp_data.target_scaler.inverse_transform(model.z0))
    np.testing.assert_allclose(z0_people, [50.0], rtol=1e-5)


def test_max_obs_scale_is_the_training_max():
    """scale: max_obs must give the training max in people (5487 on covid), not model units (1)."""
    model, exp_data = build(NODE_Z0)
    max_people = float(exp_data.target_scaler.inverse_transform(exp_data.training.y.max()))
    np.testing.assert_allclose(model.z0_params["x"].scale, max_people, rtol=1e-6)
    assert max_people > 1.0


def test_node_start_at_zero_trains():
    """
    y[0] = 0 will happen. One Adam step on the training loss must move x0 by lr * max_obs
    (0.02 * 5487 = 110 people on covid): Adam's first step moves raw by lr, x0 = scale * raw.
    With a bound at 0 the start would sit on it and not move.
    """
    model, exp_data = build([*NODE_Z0, "architecture.model.z0_cfg.x.value=0"])
    data = exp_data.training
    lr = 2e-2

    def loss(m):
        return jnp.mean((m(model_input=data) - data.y.squeeze()) ** 2)

    raw = model.z0_params["x"].raw
    grad_raw = eqx.filter_grad(loss)(model).z0_params["x"].raw
    optimizer = optax.adam(lr)
    updates, _ = optimizer.update(grad_raw, optimizer.init(raw))
    moved = eqx.tree_at(lambda m: m.z0_params["x"].raw, model, raw + updates)

    x0_before = float(model.z0_params["x"]())
    x0_after = float(moved.z0_params["x"]())
    assert x0_before == 0.0
    np.testing.assert_allclose(abs(x0_after - x0_before), lr * model.z0_params["x"].scale, rtol=1e-3)


@pytest.mark.parametrize("override", ["priors.z0.I.value=first_obs", "+priors.z0.I.scale=max_obs"],
                         ids=["first_obs", "max_obs"])
def test_obs_keyword_on_a_ude_raises(override):
    """Only the NODE's single state is observed; in a compartment model the keywords are ambiguous."""
    with pytest.raises(ValueError, match="only for a NODE"):
        build(["priors=sir_z0_new", "data=sir_synthetic", "architecture=process_perturbative", override])
