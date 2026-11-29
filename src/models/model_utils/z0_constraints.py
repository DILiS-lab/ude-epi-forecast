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
     2)  free is the log-ratio of each free compartment to S0, and the state is a
         softmax split of N: (S0, free compartments) = N * softmax(0, free).
         Every entry is positive and they sum to N by construction (so S0 > 0
         even if the optimiser pushes the free compartments up). While the free
         compartments are small next to S0 this is ~ N * exp(free): an optimiser
         step changes them by the same percentage whatever the data scaling
         (softplus moved them by a fixed amount, which at counts of people barely
         moved z0 at all). free is not passed through data_scaler: the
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
    logits = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float32), free])   # S0 has logit 0
    S0_and_free = N_scaled * jnn.softmax(logits)
    R0 = jnp.zeros((1,), dtype=jnp.float32)
    z0 = jnp.concatenate([S0_and_free, R0])  # [S0, free compartments..., R0]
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


def no_recovered_compartment(free: Float[Array, "..."],
                   N_scaled: float,
                   data_scaler: DataScaler) -> Float[Array, "D"]:
    """
    Mass-conservation z0 constraints for models without a recovered/removed compartment
    No terminal R compartment to append, so compartment_flow_early doesn't apply.
    this is for SI, SIS, SEIS
    free is the log-ratio of each free compartment to S0; the state is
    N * softmax(0, free) (see compartment_flow_early).
    """
    del data_scaler   # free is already scaled
    logits = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float32), free])   # S0 has logit 0
    return N_scaled * jnn.softmax(logits)   # [S0, free compartments...]


def mass_conservation_on_s0(free: Float[Array, "..."],
                            N_scaled: float,
                            data_scaler: DataScaler) -> Float[Array, "D"]:
    """
    Mass-conservation z0 constraints for models of the form:
    S + (other compartments...) = N

    free is the log-ratio of each free compartment to S0, and the state is a
    softmax split of N: (S0, free compartments) = N * softmax(0, free).
    Every entry is positive and they sum to N by construction.   
    """
    del data_scaler   # free is already scaled
    logits = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float32), free])   # S0 has logit 0
    return N_scaled * jnn.softmax(logits)   # [S0, free compartments...]


# Registry of available z0 constraints
z0_CONSTRAINT_REGISTRY: dict[str, z0Constraint] = {
    "positive": positive_z0,
    "compartment_flow_early" : compartment_flow_early,    # e.g seir
    "no_recovered_compartment": no_recovered_compartment,
    "mass_conservation_on_s0": mass_conservation_on_s0,
}




def z0_constraints_factory(choice: str) -> z0Constraint:
    """
    Returns constraint function from a string identifier in config
    """
    constraint_choice = str(choice).lower()

    if constraint_choice not in z0_CONSTRAINT_REGISTRY:
        raise ValueError(f" unknown choice of initial conditions {constraint_choice}")

    return z0_CONSTRAINT_REGISTRY[constraint_choice]
