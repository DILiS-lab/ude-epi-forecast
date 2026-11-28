r"""
Script to compute initial guesses for the trainable parameters in (z0) for ODEs

# NOTE: the output of each constructor is the starting value of the trainable
parameters z0_free (\xi in the notes),
e.g. for SEIR (E0_raw, I0_raw).
Here *_raw signals a trainable parameter,
not data units (unlike y_raw, compartments_raw elsewhere).

data  units = raw, unscaled
model units = scaled

Each constructor does two steps:
    1) compute a guess for the compartments it sets (e.g. E0, I0), from the data or
       at random. The guess only exists inside the constructor; it is not stored.
    2) encode the guess into z0_free, so that before any training the constraint
       maps z0_free back to the guess, with S0 and R0 added by the constraint:
           z0_constraint(z0_free) = (S0, guess, R0),   e.g. (S0, E0, I0, R0) for SEIR.
       The constructor encodes, the constraint decodes. Training then moves z0_free
       away from its starting value.
       In other words: the constraint embeds the parameter space R^k (where z0_free
       lives, unrestricted) into state space, with image the valid initial states;
       the constructor returns the preimage of the guess, z0_free = "constraint^{-1}(guess)".

Inputs are already scaled (model_input.y and N_model are the data and the
population divided by the data scaler), so the guess is scaled too.

Step 2 is encode_free (below): the constraint splits N by a softmax with S0's logit
fixed at 0, so z0_free = log(guess / S0), with S0 = N - sum(guess), is what makes
it return the guess. While the guess is small next to N, an optimiser step in
z0_free changes the compartments by the same percentage under any data scaling.
The guess must be > 0 (each constructor floors it at eps).



A constructor is selected by naming it in the prior config
as `init_strategy._target_` with `_partial_: true`.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.data.data_structures import SeriesData
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace


def encode_free(guess: Float[Array, "k"], N_model: float) -> Float[Array, "k"]:
    """
    z0_free for the softmax constraints (z0_constraints.py): the log-ratio of each
    compartment in the guess to S0 = N - sum(guess), so that
    N * softmax(0, z0_free) = (S0, guess) exactly. The guess must be > 0 with
    sum(guess) < N; S0 is floored at eps so a guess at or above N gives a large
    finite value instead of NaN.
    """
    guess = jnp.asarray(guess, dtype=jnp.float32)
    S0 = jnp.maximum(N_model - jnp.sum(guess), 1e-10)
    return jnp.log(guess) - jnp.log(S0)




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


def mlp_data_softplus_inverse(model_input: SeriesData,
                              key: jax.Array,
                              N_model: float = 1.0,) -> Float[Array, "1"]:
    """
    Initial guess for the mlp: the first observation, encoded for the positive constraint,
    so that positive_z0(z0_free) = softplus(z0_free) = y[0] before training
    (mlp_data returns y[0] unencoded, so z0 starts at softplus(y[0]) ~ 0.7 in model units)

    Returns:
        z0_free - inverse softplus of the first observation, shape (1,), model units

    Args:
        model_input - training window, y in model units
        key         - unused, every builder takes one
        N_model     - unused, every builder takes one

    Example:
        cut-off 15: y[0] = 33 people, training max 681 -> y[0] = 0.048
        -> z0_free = -3.00 -> z0 = softplus(-3.00) = 0.048 (33 people)
    """
    del key, N_model
    eps = 1e-6   # softplus(z0_free) > 0, so y[0] = 0 can't be reached exactly
    y0 = jnp.maximum(model_input.y[0], eps)
    y0_initial_raw = jnp.log(jnp.expm1(y0))   # inverse of softplus
    return jnp.array([y0_initial_raw], dtype=jnp.float32)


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
    # R0 = 0   # assume start of outbreak
    obs0 = jnp.maximum(y[0], eps)
    gamma_guess = 0.2 # recovery rate [1/time unit]
    I0_raw = obs0 / gamma_guess # Num Infected at t=0 [people]
    # S0 = N - I0_raw - R0
    # y0_initial = jnp.array([S0, I0_raw, R0], dtype=dtype)
    y0_initial_raw = jnp.asarray([I0_raw],dtype=jnp.float32)
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


def sir_syn_data(model_input: SeriesData,
                 key: jax.Array,
                 N_model: float = 1.0,) -> Float[Array, "3"]:
    """
    uses data for initial guess, for data that observes the I state directly:
    I0 = first observation.

    Matches data=sir_synthetic (data/simbaml_synthetic/SIR_full_0.csv, observed column
    Infected; the file gives beta = 0.2, gamma = 0.1, z0 = (1000, 10, 0)), where it
    starts exactly at the true I0 = 10. For incidence data (new cases) use sir_data.
    """
    del key
    y=model_input.y
    eps = 1e-10
    # R0 = 0 # assume start of outbreak
    # dataset: data/simbaml_synthetic/SIR_full_0.csv (configs/data/sir_synthetic.yaml)
    infected0 = jnp.maximum(jnp.asarray(y[0],dtype=jnp.float32),eps)  # observed I at t=0
    I0_raw = infected0 # Num Infected  at t=0 [people]
    # S0 = N - I0_raw - R0
    # y0_initial = jnp.array([S0, I0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.asarray([I0_raw],dtype=jnp.float32)
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)



def sir_rand(model_input: SeriesData,
             key: jax.Array,
             N_model: float = 1.0,) -> Float[Array, "3"]:
    """
    Random initial guess, anchored to the data: I0 is log-uniform between 1/2 and 2
    times the first observation. Uniform in log space, so x2 and /2 are equally likely
    and the range is bounded.

    Previously drew I0 uniformly up to 1e-3 * N, which is far too large on covid
    (~80,000 people against a first observation of 33). Before the z0 fix the double
    scaling happened to shrink it back to a few people; with the fix it would start
    at that size.
    """
    eps = 1e-10
    obs0 = jnp.maximum(model_input.y[0], eps)
    log_factor = jnp.log(2.0)
    key_I0, _ = jax.random.split(key, 2)
    I0_raw = obs0 * jnp.exp(jax.random.uniform(key_I0, minval=-log_factor, maxval=log_factor))
    y0_initial_raw = jnp.array([I0_raw], dtype=jnp.float32)
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)



#-----------------------------------------#
# SEIR
#-----------------------------------------#

def si_rand(model_input: SeriesData,
            key: jax.Array,
            N_model: float = 1.0) -> Float[Array, "1"]:
    """
    Random I0 for SI / SIS models. Returns a single free parameter;
    no_recovered_compartment z0 constraint handles mass conservation to [S0, I0].

    I0 is log-uniform between 1/2 and 2 times the first observation (same scheme as
    sir_rand and seir_random_uniform). Previously drawn uniformly up to 1e-3 * N, far
    too large on covid once the z0 double scaling no longer shrank it.
    """
    eps = 1e-10
    obs0 = jnp.maximum(model_input.y[0], eps)
    log_factor = jnp.log(2.0)
    I0 = obs0 * jnp.exp(jax.random.uniform(key, minval=-log_factor, maxval=log_factor))
    return encode_free(jnp.array([I0], dtype=jnp.float32), N_model)   # encode the guess (see module docstring)


def seir_data(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    Generates an initial value for y0 using the data
    """
    del key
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
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


def seir_pop(model_input: SeriesData,
             key: jax.Array,
             N_model: float = 1.0,) -> Float[Array, "3"]:
    """
    Initial guess, anchored to the population: E0, I0 and R0 are trainable.
    Use with mass_conservation_on_s0 constrained.
    """
    del model_input
    N = N_model
    eps = 1e-10
    E0_max_frac: float = 1e-4
    I0_max_frac: float = 1e-4
    R0_frac: float = 1e-4

    key_E0, key_I0 = jax.random.split(key, 2)
    E0_raw = N * jax.random.uniform(
        key_E0, shape=(), minval=eps, maxval=E0_max_frac
    )
    I0_raw = N * jax.random.uniform(
        key_I0, shape=(), minval=eps, maxval=I0_max_frac
    )
    R0_raw = N * jnp.maximum(R0_frac, eps)
    y0_initial_raw = jnp.stack([E0_raw, I0_raw, R0_raw])
    return encode_free(y0_initial_raw, N_model) 



def seir_random_uniform(model_input: SeriesData,
                        key: jax.Array,
                        N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    Random initial guess, anchored to the data: E0 and I0 are each log-uniform between
    1/2 and 2 times the first observation. Uniform in log space, so x2 and /2 are
    equally likely and the range is bounded.

    Previously drew E0, I0 uniformly up to 1e-3 * N, far too large on covid
    (~80,000 people against a first observation of 33) once the z0 double scaling no
    longer shrank it.
    """
    eps = 1e-10
    obs0 = jnp.maximum(model_input.y[0], eps)
    log_factor = jnp.log(2.0)
    key_E0, key_I0 = jax.random.split(key, 2)
    E0_raw = obs0 * jnp.exp(jax.random.uniform(key_E0, minval=-log_factor, maxval=log_factor))
    I0_raw = obs0 * jnp.exp(jax.random.uniform(key_I0, minval=-log_factor, maxval=log_factor))
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)



def seir_random_normal(model_input: SeriesData,
                       key: jax.Array,
                       N_model: float = 1.0,) -> Float[Array, "4"]:
    """
    Random initial guess, normal in log space and anchored to the data: E0 and I0 are
    log-normal around the first observation, with a spread of a factor of about e^0.5
    either way. Anchoring to the first observation keeps the start at the data's
    scale for any disease and population size.

    History: originally drew E0, I0 from an unscaled N(0, 1), which ignored the data
    and N and could be negative (the log of a negative guess is NaN). Then tried
    1e-3 * N, which is far too large on covid (~80,000 people against a first
    observation of 33): z0 never moved and basic_run stopped fitting.
    """
    eps = 1e-10
    obs0 = jnp.maximum(model_input.y[0], eps)
    log_spread = 0.5
    key_E0, key_I0 = jax.random.split(key, 2)
    E0_raw = obs0 * jnp.exp(log_spread * jax.random.normal(key_E0))
    I0_raw = obs0 * jnp.exp(log_spread * jax.random.normal(key_I0))
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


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
    del key
    eps = 1e-10
    cases0_safe = jnp.maximum(model_input.y[0], eps)
    sigma_guess = 0.3   # incubation rate [1/time index]
    gamma_guess = 0.2   # recovery rate   [1/time index]

    E0_raw = cases0_safe / jnp.maximum(sigma_guess, eps)
    I0_raw = (sigma_guess / jnp.maximum(gamma_guess, eps)) * E0_raw
    y0_initial_raw = jnp.stack([E0_raw, I0_raw])
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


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
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


#-----------------------------------------#
# SIAR
#-----------------------------------------#

def siar_data(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "2"]:
    """
    uses data for initial guess

    Observed cases are split between the symptomatic (I) and asymptomatic (A)
    compartments by prob_symptom_guess; SIAR has no E compartment so both are free.
    """
    del key
    eps = 1e-10
    obs0_safe = jnp.maximum(model_input.y[0], eps)

    gamma_I_guess  = 1.0   # recovery rate, symptomatic  [/time unit]
    gamma_A_guess  = 1.0   # recovery rate, asymptomatic [/time unit]
    prob_symptom_guess = 0.5

    # Num Infected state vector at t=0 [people]
    I0_raw = prob_symptom_guess * obs0_safe / jnp.maximum(gamma_I_guess, eps)
    A0_raw = (1.0 - prob_symptom_guess) * obs0_safe / jnp.maximum(gamma_A_guess, eps)
    # R0 = 0   # assumes start of outbreak, appended by compartment_flow_early
    y0_initial_raw = jnp.array([I0_raw, A0_raw], dtype=jnp.float32)
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


def siar_rand(model_input: SeriesData,
              key: jax.Array,
              N_model: float = 1.0,) -> Float[Array, "2"]:
    """
    uses population for scale for random initial guess
    """
    del model_input
    eps = 1e-10
    I0_max_frac = 1e-3
    A0_max_frac = 1e-3

    key_I0, key_A0 = jax.random.split(key, 2)
    I0_raw = N_model * jax.random.uniform(
        key_I0, shape=(), minval=eps, maxval=I0_max_frac
    )
    A0_raw = N_model * jax.random.uniform(
        key_A0, shape=(), minval=eps, maxval=A0_max_frac
    )
    y0_initial_raw = jnp.stack([I0_raw, A0_raw])
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


#-----------------------------------------#
# SEIAR
#-----------------------------------------#
def seiar_syn_data(model_input: SeriesData,
                   key: jax.Array,
                   N_model: float = 1.0,) -> Float[Array, "5"]:
    """
    uses data for initial guess
    """
    del key
    eps = 1e-10
    obs0_safe = jnp.maximum(model_input.y[0], eps)

    sigma_guess    = 1.0
    gamma_I_guess  = 1.0   # recovery rate [/time unit]
    gamma_A_guess  = 1.0   # recovery rate [/time unit]
    prob_symptom_guess = 0.5

    # Num Infected state vector at t=0 [people]
    E0_raw = obs0_safe / jnp.maximum(sigma_guess, eps)
    I0_raw = prob_symptom_guess * obs0_safe / jnp.maximum(gamma_I_guess,eps)
    A0_raw = (1.0 - prob_symptom_guess) * obs0_safe / jnp.maximum(gamma_A_guess, eps)
    # R0 = 0   # assumes start of outbreak
    # S0 = jnp.maximum(N - E0_raw - I0_raw - A0_raw - R0, eps)
    # y0_initial = jnp.array([S0, E0_raw, I0_raw, A0_raw, R0], dtype=jnp.float32)
    y0_initial_raw = jnp.array([E0_raw, I0_raw, A0_raw],dtype=jnp.float32)
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)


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
    del key
    eps = 1e-10
    obs0_safe = jnp.maximum(model_input.y[0], eps)

    sigma_guess    = 1.0   # E -> P latent progression rate [/time unit]
    kappa_guess    = 1.0   # P -> I/A progression rate [/time unit]
    gamma_I_guess  = 1.0   # recovery rate [/time unit]
    gamma_A_guess  = 1.0   # recovery rate [/time unit]
    prob_symptom_guess = 0.5

    E0_raw =  obs0_safe / jnp.maximum(sigma_guess, eps)
    P0_raw =  obs0_safe / jnp.maximum(kappa_guess, eps)
    I0_raw =  prob_symptom_guess * obs0_safe / jnp.maximum(gamma_I_guess, eps)
    A0_raw = (1.0 - prob_symptom_guess) * obs0_safe / jnp.maximum(gamma_A_guess, eps)

    y0_initial_raw = jnp.array([E0_raw, P0_raw, I0_raw, A0_raw],dtype=jnp.float32)
    return encode_free(y0_initial_raw, N_model)   # encode the guess (see module docstring)
