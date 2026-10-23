"""
Samplers for multistart initialisation of the kinetic parameters.

Each sampler takes a JAX key and returns the whole design: an (n_starts, n_params) table of
numbers u in [0, 1). Row k is the start of run k; column d belongs to the d-th sampled parameter.
    multi_rand_indep_init  - every u drawn independently



Which parameters are the columns:
    sampled_parameters     - walks the prior's kinetic parameters in yaml order and keeps those
                             that are trainable and have a start_dist;
                             these become the table's columns, every other parameter starts at
                             its value.




u is not a parameter value. It is the fraction of the parameter's start distribution that lies
below the start (its CDF value): u = 0.6 means 60% of start_dist lies below it. Each parameter's
start_dist (its probability distribution, from the prior yaml) turns its column into values with
from_unit, the inverse CDF, defined in
    src/models/model_utils/probability_distributions.py
so the samplers don't need to know the distributions.

Seed and key:
    seed - a whole number in the config, ode_init.ode_init_seed
    key  - JAX's input to random functions, a pair of unsigned integers: PRNGKey(seed)

The samplers are called by the start-table callback (WriteOdeInitTable in
src/utils/hydra_callbacks.py).
It makes the key from ode_init_seed, so the same ode_init_seed gives the same table in every process.
Each run then reads its own row of the table, row number ode_init.row.
The row number is an index, nothing random comes from it.
Inside a sampler every key is either split or used for exactly one draw.

Guidebook: "Multistart: seeds and keys for Latin hypercube starts".

u = uniform variate
row = design/sample/starting point
n_starts = num starting points

design matrix == table = n_starts x n_params collection of numbers

"""
from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import jax
from jaxtyping import Array, Float
# local
from src.models.model_utils.probability_distributions import (
    ProbabilityDistribution,
    probability_distribution_factory,
)




def multi_rand_indep_init(key: jax.Array,
                        *,
                        n_starts: int,
                        n_params: int)->Float[Array, "n_starts n_params"]:
    """
    Multistart with each initialisation configuration drawn independently at random
    Note uniform here doesn't mean the kinetic para are drawn from the uniform dist
    each probability dist uses from_unit(u) to map from u into the probability dist
    Row = run (start), column = sampled parameter; every entry drawn independently.


    Returns:
        u - (n_starts, n_params) table of numbers in [0, 1), the whole design.

    Args:
        key      - JAX random key for the whole design; the caller makes it from
                   ode_init_seed, so the same ode_init_seed gives the same table
        n_starts - number of runs in the design (= rows)
        n_params - number of parameters being sampled (= columns)

    """
    u = jax.random.uniform(key, shape= (n_starts, n_params))
    return u


# _target_ of a kinetic parameter block in a prior yaml
KINETIC_PARAMETER_TARGET = "src.priors.kinetic_params.KineticParameter"


def sampled_parameters(prior_cfg: Mapping[str, Any]) -> tuple[list[str], list[ProbabilityDistribution]]:
    """
    Which kinetic parameters a multistart initialisation samples: the columns of
    the sampler's table, in yaml order.

    A parameter is sampled if it is trainable and has a start_dist.
    Every other parameter starts at its value.

    Returns:
        names - sampled parameter names in yaml order; column d of the table is names[d]
        dists - their start distributions (built from start_dist), in the same order

    Args:
        prior_cfg  - the prior block of the config, cfg.priors.prior
    """
    names = []
    dists = []

    for name, block in prior_cfg.items():
        # only kinetic parameter blocks; skips the prior's own _target_ and _recursive_
        if not (isinstance(block, Mapping) and block.get("_target_") == KINETIC_PARAMETER_TARGET):
            continue

        # samplable: it trains, and the yaml says where plausible starts lie
        if not (block.get("trainable", False) and block.get("start_dist") is not None):
            continue

        names.append(name)
        dists.append(probability_distribution_factory(block["start_dist"]))

    return names, dists
