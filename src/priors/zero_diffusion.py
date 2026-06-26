"""
Zero diffusion term — placeholder that satisfies the diffusion interface
while contributing no stochastic forcing. Effectively reduces the SDE to
a pure ODE; prefer the ODE models unless you need this for a config fallback.
"""
# pylint: disable=unused-argument
from typing import Optional, Any
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx


class ZeroDiffusion(eqx.Module):
    """
    Trivial diffusion term: diffusion(t, z, args) = 0.
    """

    def __init__(self,
                 N: float = 1.0,
                 t_scale: float = 1.0,
                 **kwargs,
                 ):
        pass

    def diffusion(self,
                  _t: Float[Array, ""],
                  z: Float[Array, "D"],
                  _args: Optional[Any] = None,
                  ) -> Float[Array, "D"]:
        return jnp.zeros_like(z)
