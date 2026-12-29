"""
Unit tests for src/models/model_utils/initialisation_samplers.py

Both samplers return a (n_starts, n_params) table of u in [0, 1): row = run, column = parameter.
sampled_parameters picks which kinetic parameters are the columns.

Tests:
    test_lhs_uses_each_bin_once_per_column - each column uses every bin exactly once (LHS property)
    test_lhs_columns_shuffled_differently  - each parameter has its own shuffle (no shared diagonal)
    test_output_samplers_shapes            - both samplers return (n_starts, n_params), u in [0, 1)
    test_same_key_same_table               - same key gives the same table, another key another one

    test_picks_start_dist_in_yaml_order    - every parameter with a start_dist, in yaml order
    test_random_init_raises                - the single-start flag can't mix with ode_init
    test_start_dist_outside_bounds_raises  - a start range reaching the bounds stops the run
    test_z0_columns_after_kinetic          - z0 entries with a start_dist: columns z0.E, after kinetic
                                             (SEIR, SEPIAR, SEIS z0 blocks)
    test_z0_start_dist_outside_bounds_raises - z0 entries get the same bounds check
"""
import numpy as np
import pytest
import jax
from omegaconf import OmegaConf
# local
from src.models.model_utils.initialisation_samplers import (
    multi_rand_indep_init,
    latin_hyper_cube_init,
    sampled_parameters,
    KINETIC_PARAMETER_TARGET,
    INITIAL_CONDITION_TARGET,
)
from src.models.model_utils.probability_distributions import LogUniform, Uniform

SAMPLERS = [multi_rand_indep_init, latin_hyper_cube_init]

SEEDS = [0,1]


N_PARAMS = 3
N_STARTS = 10

@pytest.mark.parametrize("seed", SEEDS)
def test_lhs_uses_each_bin_once_per_column(seed):
    """
    Each column (one sampled parameter) uses every bin 0, ..., N_STARTS-1 exactly once:
    the Latin hypercube property. Different columns may share a bin in the same row;
    within one column no bin repeats and none is missing.
    """
    key = jax.random.PRNGKey(seed)
    # (N_STARTS, N_PARAMS) table of u in [0, 1): row = run, column = parameter
    u = latin_hyper_cube_init(key, n_starts=N_STARTS, n_params=N_PARAMS)

    # recover each entry's bin index: u in [j/N_STARTS, (j+1)/N_STARTS)  ->  j
    bins = np.floor(np.asarray(u) * N_STARTS).astype(int)

    # every bin index up to N_STARTS-1
    all_bins = np.arange(N_STARTS)

    for param_idx in range(N_PARAMS):
        # this parameter's bins over all runs; sorted they must be exactly 0, 1, ..., N_STARTS-1
        # (a repeated bin would appear twice and push another one out)
        sorted_bins = np.sort(bins[:, param_idx])
        np.testing.assert_array_equal(sorted_bins,  all_bins) # assert =


@pytest.mark.parametrize("seed", SEEDS)
def test_lhs_columns_shuffled_differently(seed):
    """
    Each parameter gets its own shuffle key. With one shared shuffle every column would hold
    the same bins in the same order, so every run would sit on the diagonal: low beta always
    with low gamma, high with high.
    """
    key = jax.random.PRNGKey(seed)
    u = latin_hyper_cube_init(key, n_starts=N_STARTS, n_params=N_PARAMS)
    bins = np.floor(np.asarray(u) * N_STARTS).astype(int)

    # compare every pair of columns; two identical columns would mean a shared shuffle
    for first_idx in range(N_PARAMS):
        for second_idx in range(first_idx + 1, N_PARAMS):
            assert not np.array_equal(bins[:, first_idx], bins[:, second_idx])


@pytest.mark.parametrize("sampler", SAMPLERS, ids=lambda s: s.__name__)  # both samplers
@pytest.mark.parametrize("seed", SEEDS) # both seeds
# a non-square table (a transposed one would fail) and a single sampled parameter
@pytest.mark.parametrize("n_starts, n_params", [(N_STARTS, N_PARAMS), (5, 1)])
def test_output_samplers_shapes(sampler, seed, n_starts, n_params):
    """
    we know the shapes we should get
    """
    key = jax.random.PRNGKey(seed)
    u = np.asarray(sampler(key, n_starts=n_starts, n_params=n_params))
    assert u.shape == (n_starts, n_params)
    assert np.all((u >= 0) & (u < 1))


@pytest.mark.parametrize("sampler", SAMPLERS, ids=lambda s: s.__name__)
@pytest.mark.parametrize("seed", SEEDS)
def test_same_key_same_table(sampler, seed):
    """
    Every job of a multistart builds or reads the same table, so the same key must give the
    same table, value for value. A different key must give a different table, otherwise the
    sampler would be ignoring its key.
    """
    # two separate calls with keys made from the same seed
    first = sampler(jax.random.PRNGKey(seed), n_starts=N_STARTS, n_params=N_PARAMS)
    second = sampler(jax.random.PRNGKey(seed), n_starts=N_STARTS, n_params=N_PARAMS)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

    # a key from another seed
    other = sampler(jax.random.PRNGKey(seed + 100), n_starts=N_STARTS, n_params=N_PARAMS)
    assert not np.array_equal(np.asarray(first), np.asarray(other))


# ----------------------------------------------------------------------------------------------
# sampled_parameters
# ----------------------------------------------------------------------------------------------

def _prior():
    """
    The kinetic block (cfg.priors.prior) of an SEIRS prior: its four parameters, one of each
    kind. sampled_parameters only reads the blocks, never builds the prior, and the kinetic
    and z0 loops are separate, so the z0 blocks below don't have to be SEIRS too.
    In this yaml order:
        beta  - trainable, start_dist         -> sampled
        gamma - trainable, start_dist         -> sampled
        sigma - not trainable, has start_dist -> sampled
        omega - trainable, no start_dist      -> starts at value (waning, R -> S)
    A new one per call, since some tests change it.
    """
    return OmegaConf.create({
        "_target_": "src.priors.seirs.PriorSeirs",
        "_recursive_": False,
        "beta": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 2.0,
                 "value": 0.3, "trainable": True,
                 "start_dist": {"dist_type": "log_uniform", "min_value": 0.15, "max_value": 1.5}},
        "gamma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 0.8,
                  "value": 0.14, "trainable": True,
                  "start_dist": {"dist_type": "uniform", "min_value": 0.1, "max_value": 0.25}},
        "sigma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.02, "upper": 1.0,
                  "value": 0.2, "trainable": False,
                  "start_dist": {"dist_type": "log_uniform", "min_value": 0.17, "max_value": 0.45}},
        "omega": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.001, "upper": 0.5,
                  "value": 0.01, "trainable": True},
    })


def test_picks_start_dist_in_yaml_order():
    """
    Every parameter with a start_dist is a column, trainable or not, in yaml order (column d
    is names[d]), each with the distribution its start_dist describes. sigma doesn't train but
    is still drawn; omega (no start_dist) starts at its value.
    """
    names, dists = sampled_parameters(_prior())
    assert names == ["beta", "gamma", "sigma"]
    # the distribution objects match each start_dist block
    assert dists == [LogUniform(min_value=0.15, max_value=1.5),
                     Uniform(min_value=0.1, max_value=0.25),
                     LogUniform(min_value=0.17, max_value=0.45)]


def test_random_init_raises():
    """
    random_init draws its own start inside KineticParameter and would overwrite the start
    chosen by ode_init, so a parameter with random_init: true raises.
    """
    prior = _prior()
    prior.gamma.random_init = True
    with pytest.raises(ValueError, match="random_init"):
        sampled_parameters(prior)


# beta's bounds are (0.05, 2.0): a range below them, one above them, and one touching a bound
@pytest.mark.parametrize("min_value, max_value", [(0.01, 1.5), (0.15, 2.5), (0.05, 1.5)])
def test_start_dist_outside_bounds_raises(min_value, max_value):
    """
    A start must lie strictly inside the bounds (lower, upper), or KineticParameter refuses it
    when each job builds its model. sampled_parameters checks the start_dist up front, so a
    multistart with a bad range stops in the callback, before any job runs.
    """
    prior = _prior()
    prior.beta.start_dist.min_value = min_value
    prior.beta.start_dist.max_value = max_value
    with pytest.raises(ValueError, match="inside its bounds"):
        sampled_parameters(prior)


# z0 blocks (cfg.priors.z0) for three compartment models. sampled_parameters only reads the
# block, never the model, so these differ in what matters to it: how many entries, which are
# sampled, and where the gaps are.
MASS_CONSERVATION_TARGET = "src.models.model_utils.initial_integration_condition.MassConservation"


def _sampled_entry(value, min_value, max_value):
    """One IntegrationInitialCondition with a start_dist (bounds (1, 1e5)) -> a z0 column."""
    return {"_target_": INITIAL_CONDITION_TARGET, "lower": 1, "upper": 1e5, "value": value,
            "trainable": True,
            "start_dist": {"dist_type": "log_uniform", "min_value": min_value, "max_value": max_value}}


def _z0_seir():
    """
    SEIR, in this yaml order:
        S - MassConservation (N - sum of the others) -> no column
        E - start_dist                               -> sampled, column z0.E
        I - trainable, no start_dist                 -> starts at value
        R - fixed at 0                               -> starts at value
    A new one per call, since some tests change it.
    """
    return OmegaConf.create({
        "S": {"_target_": MASS_CONSERVATION_TARGET},
        "E": _sampled_entry(50, 10, 1000),
        "I": {"_target_": INITIAL_CONDITION_TARGET, "lower": 1, "upper": 1e5, "value": 30,
              "trainable": True},
        "R": {"_target_": INITIAL_CONDITION_TARGET, "value": 0},
    })


def _z0_sepiar():
    """
    SEPIAR, in this yaml order (several z0 columns, with gaps between them):
        S - MassConservation -> no column
        E - start_dist       -> sampled, column z0.E
        P - start_dist       -> sampled, column z0.P
        I - no start_dist    -> starts at value
        A - start_dist       -> sampled, column z0.A
        R - fixed at 0       -> starts at value
    """
    return OmegaConf.create({
        "S": {"_target_": MASS_CONSERVATION_TARGET},
        "E": _sampled_entry(50, 10, 1000),
        "P": _sampled_entry(20, 5, 500),
        "I": {"_target_": INITIAL_CONDITION_TARGET, "lower": 1, "upper": 1e5, "value": 30,
              "trainable": True},
        "A": _sampled_entry(10, 2, 200),
        "R": {"_target_": INITIAL_CONDITION_TARGET, "value": 0},
    })


def _z0_seis():
    """
    SEIS, in this yaml order (no R: infected go back to S):
        S - MassConservation -> no column
        E - start_dist       -> sampled, column z0.E
        I - start_dist       -> sampled, column z0.I
    """
    return OmegaConf.create({
        "S": {"_target_": MASS_CONSERVATION_TARGET},
        "E": _sampled_entry(50, 10, 1000),
        "I": _sampled_entry(30, 5, 500),
    })


@pytest.mark.parametrize("z0_block, z0_columns", [
    (_z0_seir(), ["z0.E"]),
    (_z0_sepiar(), ["z0.E", "z0.P", "z0.A"]),
    (_z0_seis(), ["z0.E", "z0.I"]),
], ids=["seir", "sepiar", "seis"])
def test_z0_columns_after_kinetic(z0_block, z0_columns):
    """
    z0 entries with a start_dist are columns too, named z0.<name>, in yaml order, after all the
    kinetic columns. S (MassConservation) is never a column; entries without a start_dist start
    at their value. Each z0 column gets the distribution its start_dist describes.
    """
    names, dists = sampled_parameters(_prior(), z0_block)
    assert names == ["beta", "gamma", "sigma"] + z0_columns

    # the z0 columns' distributions, in the same order
    for column, dist in zip(names[3:], dists[3:]):
        start_dist = z0_block[column.removeprefix("z0.")].start_dist
        assert dist == LogUniform(min_value=start_dist.min_value, max_value=start_dist.max_value)


def test_z0_start_dist_outside_bounds_raises():
    """
    The z0 entries get the same checks as the kinetic ones: E's start range reaching above
    its upper bound stops the multistart, and the error names the column, z0.E.
    """
    z0 = _z0_seir()
    z0.E.start_dist.max_value = 2e5      # E's bounds are (1, 1e5)
    with pytest.raises(ValueError, match="z0.E"):
        sampled_parameters(_prior(), z0)
