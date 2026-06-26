"""
SIS mechanical prior.

Defines:
    - state space: (S, I)
    - flows: incidence, recovery
    - RHS construction via flows
    - state names: S, I
    - dim(latent) = 2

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


class PriorSis(CompartmentModelBase):
    """
    General SIS prior.
    beta is time-varying, parameterised by a learned module.
    """
    beta_model: eqx.Module
    gamma_raw: Float[Array, ""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        gamma_key, beta_key = jax.random.split(key, 2)
        self.gamma_raw = jax.random.normal(gamma_key)
        if beta_model is not None:
            self.beta_model = (
                hydra.utils.instantiate(beta_model, t_scale=self.t_scale, key=beta_key)
                if isinstance(beta_model, DictConfig) else beta_model
            )
        else:
            raise ValueError("PriorSis requires a beta_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma,
        }

    @property
    def gamma(self) -> Float[Array, ""]:
        return jax.nn.softplus(self.gamma_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "2"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, I = z
        beta_t    = self.beta_model(t)
        incidence = (beta_t / self.N) * S * I
        recovery  = self.gamma * I
        return incidence, recovery

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "2"],
               _args: Optional[Any],
               incidence: Float[Array, ""],
               recovery:  Float[Array, ""],
               ) -> Float[Array, "2"]:
        dS = -incidence + recovery
        dI =  incidence - recovery
        return jnp.stack([dS, dI])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "I")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
