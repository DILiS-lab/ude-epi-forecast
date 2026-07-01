"""
SI mechanical prior.

Defines:
    - state space: (S, I)
    - flows: incidence
    - RHS construction via flows
    - state names: S, I
    - dim(latent) = 2

No recovery: infected individuals remain infectious indefinitely.

Compartments:
    S : susceptible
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
        self.require_kinetic_models("PriorSi", beta_model=beta_model)
        self.beta_model = self.instantiate_kinetic(beta_model, self.t_scale, key)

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
                   kinetic: Optional[tuple] = None,
                   ) -> tuple[Float[Array, ""], ...]:
        if kinetic is None:
            kinetic = (self.beta_model(t),)
        (beta_t,) = kinetic
        S, I = z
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
