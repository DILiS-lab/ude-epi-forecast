"""
Unit tests for src/models/model_utils/initialisation_samplers.py

The sampler returns a (n_starts, n_params) table of u in [0, 1): row = run, column = parameter.
sampled_parameters picks which kinetic parameters are the columns.

Tests:
    test_output_samplers_shapes            - the sampler returns (n_starts, n_params), u in [0, 1)
    test_same_key_same_table               - same key gives the same table, another key another one

    test_picks_trainable_with_start_dist_in_yaml_order - only samplable parameters, in yaml order
"""
import numpy as np
import pytest
import jax
from omegaconf import OmegaConf
# local
from src.models.model_utils.initialisation_samplers import (
    multi_rand_indep_init,
    sampled_parameters,
    KINETIC_PARAMETER_TARGET,
)
from src.models.model_utils.probability_distributions import LogUniform, Uniform

SAMPLERS = [multi_rand_indep_init]

SEEDS = [0,1]


N_PARAMS = 3
N_STARTS = 10

@pytest.mark.parametrize("sampler", SAMPLERS, ids=lambda s: s.__name__)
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
    A small prior block, one kinetic parameter of each kind, in this yaml order:
        beta  - trainable, start_dist         -> sampled
        rho   - trainable, no start_dist      -> starts at value
        gamma - trainable, start_dist         -> sampled
        sigma - not trainable, has start_dist -> constant at value (start_dist ignored)
    A new one per call, since some tests change it.
    """
    return OmegaConf.create({
        "_target_": "src.priors.seir.PriorSeir",
        "_recursive_": False,
        "beta": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 2.0,
                 "value": 0.3, "trainable": True,
                 "start_dist": {"dist_type": "log_uniform", "min_value": 0.15, "max_value": 1.5}},
        "rho": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.01, "upper": 1.0,
                "value": 0.5, "trainable": True},
        "gamma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 0.8,
                  "value": 0.14, "trainable": True,
                  "start_dist": {"dist_type": "uniform", "min_value": 0.1, "max_value": 0.25}},
        "sigma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.02, "upper": 1.0,
                  "value": 0.2, "trainable": False,
                  "start_dist": {"dist_type": "log_uniform", "min_value": 0.17, "max_value": 0.45}},
    })


def test_picks_trainable_with_start_dist_in_yaml_order():
    """
    Only trainable parameters with a start_dist are columns, in yaml order (column d is
    names[d]), each with the distribution its start_dist describes. rho (no start_dist) and
    sigma (not trainable) start at their value.
    """
    names, dists = sampled_parameters(_prior())
    assert names == ["beta", "gamma"]
    # the distribution objects match each start_dist block
    assert dists == [LogUniform(min_value=0.15, max_value=1.5),
                     Uniform(min_value=0.1, max_value=0.25)]
