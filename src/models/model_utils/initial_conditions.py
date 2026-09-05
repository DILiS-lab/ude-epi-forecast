"""
Script to compute initial guesses for the trainable parameters in (y0) for neural odes

**** Note : the output of each constructor is the raw trainable parameters,
**** so, e.g. for SEIR, the constructor outputs E0_raw, I0_raw, where *_raw is signals a trainable parameter

every model gets at least two constructors : data & rand
New initial conditions should be added to the registry to be used in the builder
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.data.data_structures import SeriesData
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace


#-----------------------------------------#
# MLP
#-----------------------------------------#

def mlp_rand(model_input: SeriesData,
             key: jax.Array,
             N_model: float = 1.0,) -> Float[Array, ""]:
    """
    want a random initial y0, still needs the scale of the data due to counts versus frac
    """
    y=model_input.y
    eps = 1e-10
    data_scale_avg = jnp.mean(jnp.abs(y[:5]))
    data_scale_guarded = jnp.maximum(data_scale_avg, eps)
    y0 = data_scale_guarded * jax.random.uniform(
        key, shape=(1,), minval=0.0, maxval=1.0
    )
    y0_clipped = jnp.clip(y0, eps, None)
    y0_initial_raw = jnp.asarray(y0_clipped, dtype=jnp.float32)
    return y0_initial_raw



def mlp_data(model_input: SeriesData,
             key: jax.Array,
             N_model: float = 1.0,) ->  Float[Array,"1"]:
    """
    Generate initial guess for y0 for mlp
    using the first value of the observed data
    """
    del key
    y=model_input.y
    y0_initial_raw = jnp.array([y[0]], dtype=jnp.float32)
    return y0_initial_raw


#-----------------------------------------#
# SIR
#-----------------------------------------#

def sir_data(model_input: SeriesData,
             key: jax.Array,
             N_model: float = 1.0,) -> Float[Array, "3"]:
    """
    uses data for initial guess
    """
    del key
    y=model_input.y
    eps = 1e-10
    #R0 = eps   # assume start of outbreak
    obs0 = jnp.maximum(y[0], eps)
    gamma_guess = 0.2 # recovery rate [1/time unit]
    I0_raw = obs0 / gamma_guess # Num Infected at t=0 [people]
    # S0 = N - I0_raw - R0
    # y0_initial = jnp.array([S0, I0_raw, R0], dtype=dtype)
    y0_initial_raw = jnp.asarray([I0_raw],dtype=jnp.float32)
    return y0_initial_raw


def sir_syn_data(model_input: SeriesData,
                 key: jax.Array,
                 N_model: float = 1.0,) -> Float[Array, "3"]:
    """
    uses data for initial guess
    """
    del key
    y=model_input.y
    eps = 1e-10
    # R0 = eps # assume start of outbreak
    cases0 = jnp.maximum(jnp.asarray(y[0],dtype=jnp.float32),eps)
    gamma_guess = 1.0  # recovery rate [/day]
    I0_raw = cases0 / gamma_guess # Num Infected  at t=0 [people]
    # S0 = N - I0_raw - R0
    # y0_initial = jnp.array([S0, I0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.asarray([I0_raw],dtype=jnp.float32)
    return y0_initial_raw



def sir_rand(model_input: SeriesData,
             key: jax.Array,
             N_model: float = 1.0,) -> Float[Array, "3"]:
    """
    uses data for scale for random initial guess
    """
    del model_input
    N = N_model
    eps = 1e-10
    I0_max_frac = 1e-3
    # R0_max_frac = 1e-4

    key_I0 , _  = jax.random.split(key,2)
    I0 = N * jax.random.uniform(
        key_I0, shape=(), minval=eps, maxval=I0_max_frac
    )
    # R0 = N * jax.random.uniform(
    #     key_R0, shape=(), minval=eps, maxval=R0_max_frac)
    # ensure mass conservation
    I0_raw = jnp.clip(I0, eps, N - eps)
    # R0 = jnp.clip(R0, eps, N - I0 - eps)
    # S0 = N - I0 - R0
    # y0_initial = jnp.array([S0, I0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.array([I0_raw],dtype=jnp.float32)
    return y0_initial_raw



#-----------------------------------------#
# SEIR
#-----------------------------------------#

def si_rand(model_input: SeriesData,
            key: jax.Array,
            N_model: float = 1.0) -> Float[Array, "1"]:
    """
    Random I0 for SI / SIS models. Returns a single free parameter;
    no_recovered_compartment z0 constraint handles mass conservation to [S0, I0].
    """
    del model_input
    eps = 1e-10
    I0_max_frac = 1e-3
    I0 = N_model * jax.random.uniform(key, shape=(), minval=eps, maxval=I0_max_frac)
    return jnp.array([I0], dtype=jnp.float32)


def seir_data(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    Generates an initial value for y0 using the data
    """
    del key, N_model
    y=model_input.y
    eps = 1e-10
    # r0_init_frac  = eps # assume start of outbreak
    cases0_safe = jnp.maximum(y[0],eps)
    sigma_guess = 0.3
    gamma_guess = 0.2  # recovery rate [1/time index]

    E0_raw = cases0_safe / sigma_guess
    I0_raw = (sigma_guess / gamma_guess) * E0_raw
    # R0 = N * r0_init_frac
    # S0 = N - E0_raw - I0_raw - R0
    # y0_initial = jnp.array([S0, E0_raw, I0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return y0_initial_raw




def seir_random_uniform(model_input: SeriesData,
                        key: jax.Array,
                        N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    Generates an initial random value for y0
    """
    del model_input
    N = N_model
    eps = 1e-10
    key_E0, key_I0 = jax.random.split(key,2)

    E0_max_frac: float = 1e-3
    I0_max_frac: float = 1e-3
    r0_frac: float = 1e-7

    E0_raw = N * jax.random.uniform(key_E0, shape=(), minval=eps, maxval=E0_max_frac)
    I0_raw = N * jax.random.uniform(key_I0, shape=(), minval=eps, maxval=I0_max_frac)
    R0 = N * r0_frac

    E0_raw = jnp.clip(E0_raw, eps, N - eps)
    I0_raw = jnp.clip(I0_raw, eps, N - E0_raw - R0 - eps)
    # S0 = N - E0_raw - I0_raw- R0

    # y0_initial = jnp.array([S0, E0_raw, I0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return y0_initial_raw



def seir_random_normal(model_input: SeriesData,
                       key: jax.Array,
                       N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    Initialisation from random values sampled in a normal distribution
    a scale factor is substracted, this is from fitting observation
    """
    del model_input, N_model
    key_E0, key_I0 = jax.random.split(key,2)
    factor = 10.0
    E0_raw = jax.random.normal(key_E0) - factor
    I0_raw = jax.random.normal(key_I0) - factor
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return y0_initial_raw




def seir_data_informed(model_input: SeriesData,
                       key: jax.Array,
                       N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    temporarily use gamma_guess , sigma_guess - will be replaced by parameter estimation
    """
    del key, N_model
    y=model_input.y
    eps = 1e-10
    cases0_safe = jnp.maximum(float(y[0]), eps)
    sigma_guess = 0.3
    gamma_guess = 0.2 # recovery rate [/time unit]

    E0_raw =  cases0_safe / jnp.maximum(sigma_guess, eps)
    I0_raw = (sigma_guess / jnp.maximum(gamma_guess, eps)) * E0_raw
    # R0 = eps
    # S0 = float(N) - E0_raw - I0_raw - R0
    # if S0 < 0:
    #     raise ValueError(f"Invalid initial condition: S0={S0} < 0")
    # y0_raw = jnp.array([S0, E0_raw, I0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return y0_initial_raw


#-----------------------------------------#
# SEIS
#-----------------------------------------#

def seis_data(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "2"]:
    """
    uses data for initial guess

    SEIS is (S, E, I) with recovery returning to S, so there is no removed
    compartment and both E0 and I0 are free. Pair with the
    no_recovered_compartment z0 constraint: [E0_raw, I0_raw] -> [S0, E0, I0].
    """
    del key, N_model
    eps = 1e-10
    cases0_safe = jnp.maximum(model_input.y[0], eps)
    sigma_guess = 0.3   # incubation rate [1/time index]
    gamma_guess = 0.2   # recovery rate   [1/time index]

    E0_raw = cases0_safe / jnp.maximum(sigma_guess, eps)
    I0_raw = (sigma_guess / jnp.maximum(gamma_guess, eps)) * E0_raw
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return y0_initial_raw


def seis_rand(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "2"]:
    """
    uses population for scale for random initial guess

    Two free compartments (E0, I0) — SEIS has no removed compartment.
    """
    del model_input
    N = N_model
    eps = 1e-10
    E0_max_frac: float = 1e-3
    I0_max_frac: float = 1e-3

    key_E0, key_I0 = jax.random.split(key, 2)
    E0_raw = N * jax.random.uniform(
        key_E0, shape=(), minval=eps, maxval=E0_max_frac
    )
    I0_raw = N * jax.random.uniform(
        key_I0, shape=(), minval=eps, maxval=I0_max_frac
    )
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return y0_initial_raw


#-----------------------------------------#
# SIAR
#-----------------------------------------#

def siar_data(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "2"]:
    """
    uses data for initial guess

    Observed cases are split between the symptomatic (I) and asymptomatic (A)
    compartments by prob_sym_guess; SIAR has no E compartment so both are free.
    """
    del key, N_model
    eps = 1e-10
    obs0_safe = jnp.maximum(model_input.y[0], eps)

    gamma_I_guess  = 1.0   # recovery rate, symptomatic  [/time unit]
    gamma_A_guess  = 1.0   # recovery rate, asymptomatic [/time unit]
    prob_sym_guess = 0.5

    # Num Infected state vector at t=0 [people]
    I0_raw = prob_sym_guess * obs0_safe / jnp.maximum(gamma_I_guess, eps)
    A0_raw = (1.0 - prob_sym_guess) * obs0_safe / jnp.maximum(gamma_A_guess, eps)
    # R0 = eps   # assumes start of outbreak, appended by compartment_flow_early
    y0_initial_raw = jnp.array([I0_raw, A0_raw], dtype=jnp.float32)
    return y0_initial_raw


def siar_rand(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "2"]:
    """
    uses population for scale for random initial guess
    """
    del model_input
    N = N_model
    eps = 1e-10
    I0_max_frac = 1e-3
    A0_max_frac = 1e-3

    key_I0, key_A0 = jax.random.split(key, 2)
    I0_raw = N * jax.random.uniform(
        key_I0, shape=(), minval=eps, maxval=I0_max_frac
    )
    A0_raw = N * jax.random.uniform(
        key_A0, shape=(), minval=eps, maxval=A0_max_frac
    )
    y0_initial_raw = jnp.stack([I0_raw, A0_raw])
    return y0_initial_raw


#-----------------------------------------#
# SEIAR
#-----------------------------------------#
def seiar_syn_data(model_input: SeriesData,
                   key: jax.Array,
                   N_model: float = 1.0,) -> Float[Array, "5"]:
    """
    uses data for initial guess
    """
    del key, N_model
    eps = 1e-10
    obs0_safe = jnp.maximum(model_input.y[0], eps)

    sigma_guess    = 1.0
    gamma_I_guess  = 1.0   # recovery rate [/time unit]
    gamma_A_guess  = 1.0   # recovery rate [/time unit]
    prob_sym_guess = 0.5

    # Num Infected state vector at t=0 [people]
    E0_raw = obs0_safe / jnp.maximum(sigma_guess, eps)
    I0_raw = prob_sym_guess * obs0_safe / jnp.maximum(gamma_I_guess,eps)
    A0_raw = (1.0 - prob_sym_guess) * obs0_safe / jnp.maximum(gamma_A_guess, eps)
    # R0 = eps   # assumes start of outbreak
    # S0 = jnp.maximum(N - E0_raw - I0_raw - A0_raw - R0, eps)
    # y0_initial = jnp.array([S0, E0_raw, I0_raw, A0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.array([E0_raw, I0_raw, A0_raw],dtype=jnp.float32)
    return y0_initial_raw


#-----------------------------------------#
# SEPIAR
#-----------------------------------------#
def sepiar_syn_data(model_input: SeriesData,
                    key: jax.Array,
                    N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    uses data for initial guess

    Free compartments are (E, P, I, A); compartment_flow_early derives S and R.
    Each compartment is guessed as inflow / outflow-rate at t=0.
    """
    del key, N_model
    eps = 1e-10
    obs0_safe = jnp.maximum(model_input.y[0], eps)

    sigma_guess    = 1.0   # E -> P latent progression rate [/time unit]
    kappa_guess    = 1.0   # P -> I/A progression rate [/time unit]
    gamma_I_guess  = 1.0   # recovery rate [/time unit]
    gamma_A_guess  = 1.0   # recovery rate [/time unit]
    prob_sym_guess = 0.5

    E0_raw =  obs0_safe / jnp.maximum(sigma_guess, eps)
    P0_raw =  obs0_safe / jnp.maximum(kappa_guess, eps)
    I0_raw =  prob_sym_guess * obs0_safe / jnp.maximum(gamma_I_guess, eps)
    A0_raw = (1.0 - prob_sym_guess) * obs0_safe / jnp.maximum(gamma_A_guess, eps)

    y0_initial_raw = jnp.array([E0_raw, P0_raw, I0_raw, A0_raw],dtype=jnp.float32)
    return y0_initial_raw
