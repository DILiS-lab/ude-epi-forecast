"""
Unit tests for src/models/model_utils/initialisation_samplers.py

Both samplers return a (n_starts, n_params) table of u in [0, 1): row = run, column = parameter.

Tests:
    test_lhs_uses_each_bin_once_per_column - each column uses every bin exactly once (LHS property)
    test_lhs_columns_shuffled_differently  - each parameter has its own shuffle (no shared diagonal)
    test_output_samplers_shapes            - both samplers return (n_starts, n_params), u in [0, 1)
    test_same_key_same_table               - same key gives the same table, another key another one
"""
import numpy as np
import pytest
import jax
# local
from src.models.model_utils.initialisation_samplers import multi_rand_indep_init, latin_hyper_cube_init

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
