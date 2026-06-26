"""
SEIS mechanical prior.

Defines:
    - state space: (S, E, I)
    - flows: incidence, progression, recovery
    - RHS construction via flows
    - state names: S, E, I
    - dim(latent) = 3

No immunity: recovered individuals return directly to S.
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
import hydra
from omegaconf import DictConfig
from src.priors.base_mechanical_prior import CompartmentModelBase

FlowTuple = tuple[Float[Array, ""], ...]


class PriorSeis(CompartmentModelBase):
    """
    General SEIS prior.
    beta is time-varying, parameterised by a learned module.
    """
    beta_model: eqx.Module
    gamma_raw: Float[Array, ""]
    sigma_raw: Float[Array, ""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        sigma_key, gamma_key, beta_key = jax.random.split(key, 3)
        self.sigma_raw = jax.random.normal(sigma_key)
        self.gamma_raw = jax.random.normal(gamma_key)
        if beta_model is not None:
            self.beta_model = (
                hydra.utils.instantiate(beta_model, t_scale=self.t_scale, key=beta_key)
                if isinstance(beta_model, DictConfig) else beta_model
            )
        else:
            raise ValueError("PriorSeis requires a beta_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma,
            "sigma": self.sigma,
        }

    @property
    def gamma(self) -> Float[Array, ""]:
        gamma_min, gamma_max = 0.01, 0.5
        return gamma_min + (gamma_max - gamma_min) * jax.nn.sigmoid(self.gamma_raw)

    @property
    def sigma(self) -> Float[Array, ""]:
        return jax.nn.sigmoid(self.sigma_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "3"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, E, I = z
        beta_t      = self.beta_model(t)
        incidence   = (beta_t / self.N) * S * I
        progression = self.sigma * E
        recovery    = self.gamma * I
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

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
