"""
Module to map trainable unconstrained parameters (fre) to valid initial state z0

This acts on every forward pass

All of the form:
    free: trainable parameters : length k array
    N_scaled: total population (optional)
    data_scaler: DataScaler fitted on training observations
Outputs:
    z0 : length D = model dim
"""
from __future__ import annotations
from collections.abc import Callable
import jax.numpy as jnp
import jax.nn as jnn
from jaxtyping import Float, Array
from src.data.data_scalings import DataScaler
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace

z0Constraint = Callable[..., Array]


def compartment_flow_early(free: Float[Array, "..."],
                            N_scaled: float,
                            data_scaler: DataScaler)->Float[Array, "D"]:
    """
    NOTE ;
     1)  Implements mass conservation
     2)  free is already in model (scaled) units, so the only map applied to it is
         softplus, for positivity. It is not passed through data_scaler: the
         constructors work on scaled inputs, and scaling again here would scale
         the free compartments twice (see tests/test_z0_initialisation.py).

    Works for any compartment model of the form:
    S + (other compartments...) + R = N

    R0 = 0 - suitable for early epidemic. Exactly 0 rather than a small eps:
    R0 is not trainable, nothing divides by R or takes its log unguarded, and
    0 stays 0 under every data scaler (an eps set in model units would not).
    Early epidemic compartment z0:
        z0 = [S0, free compartments..., R0]

    for SEIR
    E0 = free_processed[0]
    I0 = free_processed[1]

    for SIR
    I0 = free_processed
    """
    del data_scaler   # free is already scaled
    free_processed = jnn.softplus(free)
    R0 = jnp.zeros((1,), dtype=jnp.float32)
    S0 = jnp.asarray(
        [N_scaled - jnp.sum(free_processed) - R0[0]],
        dtype=jnp.float32,)
    z0 = jnp.concatenate([S0, free_processed, R0])  # requires arrays
    return z0


def positive_z0(free: Float[Array, "..."],
                N_scaled: float,
                data_scaler: DataScaler)->Float[Array, "D"]:
    """
    Generic positive initial state.
    Used for unconstrained latent ODEs / MLP ODEs.
    """
    del N_scaled, data_scaler
    pos_free = jnn.softplus(free)
    return pos_free


def identity(free: Float[Array, "..."],
                N_scaled: float,
                data_scaler: DataScaler)->Float[Array, "D"]:
    """
    Generic positive initial state.
    Used for unconstrained latent ODEs / MLP ODEs.
    """
    del N_scaled, data_scaler
    return free


def no_recovered_compartment(free: Float[Array, "..."],
                   N_scaled: float,
                   data_scaler: DataScaler) -> Float[Array, "D"]:
    """
    Mass-conservation z0 constraints for models without a recovered/removed compartment
    No terminal R compartment to append, so compartment_flow_early doesn't apply.
    this is for SI, SIS, SEIS
    free is already in model (scaled) units; only softplus is applied (see
    compartment_flow_early).
    """
    del data_scaler   # free is already scaled
    free_processed = jnn.softplus(free)
    S0 = jnp.asarray([N_scaled - jnp.sum(free_processed)], dtype=jnp.float32)
    return  jnp.concatenate([S0, free_processed])


# Registry of available z0 constraints
z0_CONSTRAINT_REGISTRY: dict[str, z0Constraint] = {
    "positive": positive_z0,
    "compartment_flow_early" : compartment_flow_early,    # e.g seir
    "identity" : identity,
    "no_recovered_compartment": no_recovered_compartment,
}




def z0_constraints_factory(choice: str) -> z0Constraint:
    """
    Returns constraint function from a string identifier in config
    """
    constraint_choice = str(choice).lower()

    if constraint_choice not in z0_CONSTRAINT_REGISTRY:
        raise ValueError(f" unknown choice of initial conditions {constraint_choice}")

    return z0_CONSTRAINT_REGISTRY[constraint_choice]
