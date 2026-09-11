"""
SEIS mechanical prior.

Defines:
    - state space: (S, E, I)
    - flows: incidence, progression, recovery
    - RHS construction via flows
    - state names: S, E, I
    - dim(latent) = 3

No immunity: recovered individuals return directly to S.

Compartments:
    S : susceptible
    E : exposed
    I : infected
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
# pylint: disable=arguments-differ
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
from src.priors.base_compartment_model import CompartmentModelBase


class PriorSeis(CompartmentModelBase):
    """
    General SEIS prior.
    """
    beta:  eqx.Module
    gamma: eqx.Module
    sigma: eqx.Module

    def __init__(self,
                 N: float,
                 key: jax.Array,
                 beta:  eqx.Module | None = None,
                 gamma: eqx.Module | None = None,
                 sigma: eqx.Module | None = None,
                 ):
        super().__init__(N=N)
        sigma_key, gamma_key, beta_key = jax.random.split(key, 3)

        self.require_kinetic_models(
            "PriorSeis", beta=beta, gamma=gamma, sigma=sigma)

        self.beta  = self.instantiate_kinetic(beta,  beta_key)
        self.gamma = self.instantiate_kinetic(gamma, gamma_key)
        self.sigma = self.instantiate_kinetic(sigma, sigma_key)

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        return {
            "beta":  self.beta(),
            "gamma": self.gamma(),
            "sigma": self.sigma(),
        }

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "3"],
                   _args: Optional[Any] = None,
                   kinetic: Optional[tuple] = None,
                   ) -> tuple[Float[Array, ""], ...]:
        if kinetic is None:
            kinetic = (self.beta(), self.gamma(), self.sigma())
        beta_t, gamma_t, sigma_t = kinetic
        S, E, I = z
        incidence   = (beta_t / self.N) * S * I
        progression = sigma_t * E
        recovery    = gamma_t * I
        return incidence, progression, recovery

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "3"],
               _args: Optional[Any],
               incidence:   Float[Array, ""],
               progression: Float[Array, ""],
               recovery:    Float[Array, ""],
               ) -> Float[Array, "3"]:
        dS = -incidence   + recovery
        dE =  incidence   - progression
        dI =  progression - recovery
        return jnp.stack([dS, dE, dI])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "E", "I")
