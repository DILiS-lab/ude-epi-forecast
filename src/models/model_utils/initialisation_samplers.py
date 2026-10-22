"""
This modules assembles samplers for multistart initialisation

NOTE:
seed - whole number
key - input to random func, pair of two non-neg integers
our samplers take in a seed, and convert it to a key inside


"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float



def random_init(ode_init_seed: int, n_starts: int, n_params: int)-> Float[Array, "n_params"]:
    """
    M

    Returns:
        u - a array of numbers in [0,1] of length n_params

    Args:
        key -
        n_params - number of parameters for initialisation

    """
    del n_starts
    key = jax.random.fold_in(jax.random.PRNGKey(ode_init_seed), 1)
    u = jax.random.uniform(key, shape= (n_params,))
    return u


def latin_hyper_cube(ode_init_seed: int,n_starts: int, n_params: int)-> Float[Array, "n_params"]:
    """

    https://en.wikipedia.org/wiki/Latin_hypercube_sampling

    suppose you have kinetic params B,C each with boundaries e.g (B_min, B_max) and we want n_starts=4
    1. partition (B_min , B_max) into 4-bins indexed like j=0,1,2,3. Similarly C with indices k=0,1,2,3 .

    2. shuffle the j's and the k's separately e.g.j'=(2,0,3,1) , k'=(3,2,1,0)

    2. construct a product of (j_i ,k_i) and then shuffle. each shuffle is a config
    so, design = { (2,3) , (0,2), (3,1), (1,0) } , set of points/configurations

    3. within each bin sample a value using a uniform distribution. so for (2,3)
    the value of B is Uniform distribution over the 2nd bin within the partition of (B_min , B_max)

    In general;
    bin_i = [j/n_start,  (j+1)/n_start)
    u = (j + U) / n_start , U is uniform in [0,1)

    ode_init_seed picks both the design and the run: design = ode_init_seed // n_starts
    (which shuffles), row = ode_init_seed % n_starts (which pair). Sweeping ode_init_seed over
    0..n_starts-1 gives the n_starts runs of one design.

    design matrix / table = n_starts x n_params collection of numbers
    Returns:
        u - array of length n_params, each in [0, 1): this run's point of the design

    Args:
        ode_init_seed - which design and which row of it (see above)
        n_starts      - number of runs in the design (bins per parameter)
        n_params      - number of parameters being sampled
    """

    #  Seeds are grouped in blocks
    hypercube = ode_init_seed // n_starts        # which block of n_starts runs: which shuffles


    # remainder, it's the position inside the block
    run = ode_init_seed % n_starts

    shuffle_key = jax.random.PRNGKey(hypercube)  # the same for every run in the block


    u = []
    for param_count in range(n_params):
        # each parameter gets its own key, so B and C are shuffled differently
        # (one shared shuffle would put every run on the diagonal: bins (0,0), (1,1), ...)


        param_key = jax.random.fold_in(shuffle_key, param_count)
        # shuffle the bins 0..n_starts-1 (the same shuffle for every run in the block),
        # then take this run's entry: every bin is used by exactly one run


        j = jax.random.permutation(param_key, n_starts)[run]
        # a random point inside the bin, different for each run


        uniform_sample = jax.random.uniform(jax.random.fold_in(param_key, run))
        # bin j of [0, 1) is [j/n_starts, (j+1)/n_starts); move uniform_sample of the way into it


        u.append((j + uniform_sample) / n_starts)

    return jnp.stack(u)    # one u in [0, 1) per parameter
