"""
Zero drift term — use when building a pure diffusion SDE (no drift).
"""
# pylint: disable=unused-argument
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx


class ZeroDrift(eqx.Module):
    """
    Trivial drift term: derivs(t, z, args) = 0.
    Plug in as self.drift to reduce any SDE to pure diffusion.
    """

    def __init__(self,
                 N: float = 1.0,
                 t_scale: float = 1.0,
                 key: Optional[jax.Array] = None,
                 ):
        pass

    def derivs(self,
               _t: Float[Array, ""],
               z: Float[Array, "D"],
               _args: Optional[Any] = None,
               ) -> Float[Array, "D"]:
        return jnp.zeros_like(z)
