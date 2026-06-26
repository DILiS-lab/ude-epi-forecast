"""
SI mechanical prior.

Defines:
    - state space: (S, I)
    - flows: incidence
    - RHS construction via flows
    - state names: S, I
    - dim(latent) = 2

No recovery: infected individuals remain infectious indefinitely.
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


class PriorSi(CompartmentModelBase):
    """
    General SI prior.
    beta is time-varying, parameterised by a learned module.
    """
    beta_model: eqx.Module

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        if beta_model is not None:
            self.beta_model = (
                hydra.utils.instantiate(beta_model, t_scale=self.t_scale, key=key)
                if isinstance(beta_model, DictConfig) else beta_model
            )
        else:
            raise ValueError("PriorSi requires a beta_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta": self.beta_model(t0),
        }

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "2"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, I = z
        beta_t    = self.beta_model(t)
        incidence = (beta_t / self.N) * S * I
        return (incidence,)

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "2"],
               _args: Optional[Any],
               incidence: Float[Array, ""],
               ) -> Float[Array, "2"]:
        dS = -incidence
        dI =  incidence
        return jnp.stack([dS, dI])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "I")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
