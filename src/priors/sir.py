"""
SIR compartment prior.

Defines:
    - state space: (S, I, R)
    - flows: incidence, recovery
    - RHS(derivs) construction via flows
    - state names : S,I,R
    - dim(latent) = 3

Compartments:
    S : susceptible
    I : infected
    R : removed
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
from src.priors.base_compartment_model import CompartmentModelBase


class PriorSir(CompartmentModelBase):
    """
    SIR prior

    Kinetic parameter parameterisation is determined by
    config that calls function in src/priors/kinetic_params.py
    """
    beta_model:  eqx.Module
    gamma_model: eqx.Module

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model:  eqx.Module | None = None,
                 gamma_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N,t_scale=t_scale)
        gamma_key, beta_key = jax.random.split(key,2)

        self.require_kinetic_models("PriorSir", beta_model=beta_model, gamma_model=gamma_model)

        self.beta_model  = self.instantiate_kinetic(beta_model,  self.t_scale, beta_key)
        self.gamma_model = self.instantiate_kinetic(gamma_model, self.t_scale, gamma_key)


    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        kinetic dict
        """
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma_model(t0),
        }


    def base_flows(self,
                t: Float[Array, ""],
                z: Float[Array, "3"],
                _args: Optional[Any]=None,
                kinetic: Optional[tuple] = None,
                ) -> tuple[Float[Array, ""], ...]:
        """
        outputs untrained compartment flows
        """
        if kinetic is None:
            kinetic = (self.beta_model(t), self.gamma_model(t))
        beta_t, gamma_t = kinetic
        S, I, _ = z
        incidence   = (beta_t/self.N)  * S * I
        recovery    =  gamma_t * I
        return incidence, recovery


    def rhs( self,
                _t: Float[Array, ""],
                _z: Float[Array, "3"],
                _args: Optional[Any],
                incidence : Float[Array, ""],
                recovery  : Float[Array, ""]
                ) -> Float[Array, "3"]:
        """
        constructs SIR derivs using preconstructed flows
        """
        dS = - incidence
        dI =   incidence - recovery
        dR =   recovery
        return jnp.stack([dS, dI, dR])


    @property
    def state_names(self) -> tuple[str, ...]:
        """
        useful for plotting and logging
        """
        return ("S","I","R")
