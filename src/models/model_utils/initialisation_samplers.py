"""
Samplers for multistart initialisation of the kinetic parameters.

Each sampler takes a JAX key and returns the whole design: an (n_starts, n_params) table of
numbers u in [0, 1). Row k is the start of run k; column d belongs to the d-th sampled parameter.
    multi_rand_indep_init  - every u drawn independently
    latin_hyper_cube_init  - Latin hypercube: each column uses each of its n_starts bins once



Which parameters are the columns:
    sampled_parameters     - walks the prior's kinetic parameters in yaml order and keeps those
                             that are trainable and have a start_dist, minus ode_init.hold_fixed;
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
u table = LHS design
bins = random permutation per variable / strata
n_starts = num starting points
jitter = U_ij , uniform random pt within a stratum

design matrix == table = n_starts x n_params collection of numbers

Latin Hyper Cube
https://en.wikipedia.org/wiki/Latin_hypercube_sampling

    if we have kinetic params B,C with boundaries e.g (B_min, B_max) and n_starts=4
    1. partition (B_min , B_max) into 4 bins of equal probability, indexed j=0,1,2,3.
       Similarly C with indices k=0,1,2,3.
       These are the equal-width bins of [0, 1)
       The from_unit maps them onto B,C's range.

    2. shuffle the j's and the k's separately e.g. one shuffle gives j'=(2,0,3,1) , k'=(3,2,1,0)

    3. pair the shuffles up entry by entry (j'_i, k'_i), run i takes entry i of each shuffle,
    so, design = [ (2,3) , (0,2), (3,1), (1,0) ] , one point/configuration per run

    4. within each bin pick a uniform random point, the jitter U. So for (2,3), B gets
    u = 2 + U in [2, 3), and u_normalised = (2 + U)/4 in bin 2 of [0, 1).
    The actual value comes from_unit(u_normalised) of B's start_dist.
    So inside the bin the value follows start_dist (e.g. log-uni)

"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from typing import Any
import jax
import jax.numpy as jnp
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


def latin_hyper_cube_init(key :jax.Array,
                          *,
                          n_starts: int,
                          n_params: int)-> Float[Array, "n_starts n_params"]:
    """

    j'th bin = bin_j = [j/n_starts,  (j+1)/n_starts)   (a bin of [0, 1))
    u  = j + U          in [j, j+1),  U is uniform in [0,1): the jitter
    u_normalised = u / n_starts   in bin_j; this is what the module docstring calls u

    Returns:
        u_normalised - (n_starts, n_params) table of numbers in [0, 1), the whole design.
                       Row = run (start), column = sampled para.
                       Run k reads row k.
                       Each para's start_dist turns its column into values (from_unit).

    Args:
        key      - JAX random key for the whole design; the caller makes it from
                   ode_init_seed, same ode_init_seed gives same table
        n_starts - num of runs in the lhs (= bins per para)
        n_params - num of param being sampled (= columns)
    """
    # two jobs: shuffles and jitter
    perm_key, jitter_key = jax.random.split(key)

    # one shuffle key per parameter - so n_params keys
    perm_keys = jax.random.split(perm_key, n_params)

    # store one shuffled column of bin indices - per parameter
    columns = []

    # loop through parameters - shuffle indices for each
    for parameter_idx in range(n_params):
        # parameter's bins, shuffled
        columns.append(jax.random.permutation(perm_keys[parameter_idx], n_starts))



    # (n_starts, n_params) table of bin indices 0,...,n_starts-1
    # row = run, column = sampled parameter; e.g. row 0 = [2, 1, 3]
    # indices below: i = run, d = parameter, j = bin
    bins = jnp.stack(columns, axis=1)


    # one draw: position inside each bin
    # (n_starts, n_params) - table of random numbers in [0,1)
    # jitter_{i,d} - where inside its bin run i's parameter d starts
    jitter = jax.random.uniform(jitter_key, (n_starts, n_params))

    ## u_{i,d} in [0, n_starts), u_normalised_{i,d} in [0, 1), for every run i and parameter d

    # add to put each start inside its bin
    # integer bin j + fraction jitter_{i,d} in [0,1) -> a point in [j, j+1), overall in [0, n_starts)
    u = (bins + jitter)

    # divide by n_starts to make each entry in [0,1)
    u_normalised = u / n_starts
    return u_normalised




# _target_ of a kinetic parameter block in a prior yaml
KINETIC_PARAMETER_TARGET = "src.priors.kinetic_params.KineticParameter"


def sampled_parameters(prior_cfg: Mapping[str, Any],
                       hold_fixed: Sequence[str]) -> tuple[list[str], list[ProbabilityDistribution]]:
    """
    Which kinetic parameters a random or multistart initialisation samples: the columns of
    the sampler's table, in yaml order.

    A parameter is sampled if it is trainable, has a start_dist, and is not in hold_fixed.
    Every other parameter starts at its value.

    Returns:
        names - sampled parameter names in yaml order; column d of the table is names[d]
        dists - their start distributions (built from start_dist), in the same order

    Args:
        prior_cfg  - the prior block of the config, cfg.priors.prior
        hold_fixed - names of samplable parameters to keep at their value this run

    Raises:
        ValueError - a name in hold_fixed is not a samplable parameter (a typo, or a parameter
                     without start_dist), a parameter has random_init: true, or a sampled
                     parameter's start_dist reaches its bounds (lower, upper)
    """
    names = []
    dists = []
    # every parameter that could be sampled, to check hold_fixed against
    samplable = []

    for name, block in prior_cfg.items():
        # only kinetic parameter blocks; skips the prior's own _target_ and _recursive_
        if not (isinstance(block, Mapping) and block.get("_target_") == KINETIC_PARAMETER_TARGET):
            continue

        # random_init draws its own start inside KineticParameter and would overwrite ours
        if block.get("random_init", False):
            raise ValueError(
                f"'{name}' has random_init: true, but the start is chosen by ode_init. "
                f"Remove random_init, or use ode_init=fixed_initial_value."
            )

        # samplable: it trains, and the yaml says where plausible starts lie
        if not (block.get("trainable", False) and block.get("start_dist") is not None):
            continue
        samplable.append(name)

        # held at its value this run, still trains
        if name in hold_fixed:
            continue

        dist = probability_distribution_factory(block["start_dist"])

        # every start must lie strictly inside the bounds (KineticParameter checks the same, but
        # only when each job builds its model; checking here stops a multistart before any job)
        if not block.lower < dist.min_value < dist.max_value < block.upper:
            raise ValueError(
                f"'{name}': start_dist [{dist.min_value}, {dist.max_value}] must lie strictly "
                f"inside its bounds ({block.lower}, {block.upper}). Narrow the start_dist or "
                f"widen lower/upper."
            )

        names.append(name)
        dists.append(dist)

    # a hold_fixed name that matches nothing samplable would silently do nothing
    not_samplable = [name for name in hold_fixed if name not in samplable]
    if not_samplable:
        raise ValueError(
            f"hold_fixed has {not_samplable}, which are not samplable parameters "
            f"(trainable with a start_dist). Samplable here: {samplable}"
        )

    return names, dists
