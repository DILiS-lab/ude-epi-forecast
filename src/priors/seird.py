"""
SEIRD mechanical prior.

Defines:
    - state space: (S, E, I, R, D)
    - flows: incidence, progression, recovery, death
    - RHS construction via flows
    - state names: S, E, I, R, D
    - dim(latent) = 5

Infected individuals either recover (gamma) or die (delta).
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


class PriorSeird(CompartmentModelBase):
    """
    General SEIRD prior.
    beta is time-varying, parameterised by a learned module.
    """
    beta_model: eqx.Module
    gamma_raw: Float[Array, ""]
    sigma_raw: Float[Array, ""]
    delta_raw: Float[Array, ""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        sigma_key, gamma_key, delta_key, beta_key = jax.random.split(key, 4)
        self.sigma_raw = jax.random.normal(sigma_key)
        self.gamma_raw = jax.random.normal(gamma_key)
        self.delta_raw = jax.random.normal(delta_key)
        if beta_model is not None:
            self.beta_model = (
                hydra.utils.instantiate(beta_model, t_scale=self.t_scale, key=beta_key)
                if isinstance(beta_model, DictConfig) else beta_model
            )
        else:
            raise ValueError("PriorSeird requires a beta_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma,
            "sigma": self.sigma,
            "delta": self.delta,
        }

    @property
    def gamma(self) -> Float[Array, ""]:
        gamma_min, gamma_max = 0.01, 0.5
        return gamma_min + (gamma_max - gamma_min) * jax.nn.sigmoid(self.gamma_raw)

    @property
    def sigma(self) -> Float[Array, ""]:
        return jax.nn.sigmoid(self.sigma_raw)

    @property
    def delta(self) -> Float[Array, ""]:
        delta_min, delta_max = 0.0001, 0.1
        return delta_min + (delta_max - delta_min) * jax.nn.sigmoid(self.delta_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "5"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, E, I, _, _ = z
        beta_t      = self.beta_model(t)
        incidence   = (beta_t / self.N) * S * I
        progression = self.sigma * E
        recovery    = self.gamma * I
        death       = self.delta * I
        return incidence, progression, recovery, death

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "5"],
               _args: Optional[Any],
               incidence:   Float[Array, ""],
               progression: Float[Array, ""],
               recovery:    Float[Array, ""],
               death:       Float[Array, ""],
               ) -> Float[Array, "5"]:
        dS = -incidence
        dE =  incidence   - progression
        dI =  progression - recovery - death
        dR =  recovery
        dD =  death
        return jnp.stack([dS, dE, dI, dR, dD])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "E", "I", "R", "D")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
