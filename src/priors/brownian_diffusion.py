"""
Brownian motion (Wiener process) diffusion term for SDEs.
"""
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx


class BrownianMotion(eqx.Module):
    """
    Isotropic diffusion g(t, z) = sigma * I.
    sigma is a trainable scalar; the actual randomness comes from
    VirtualBrownianTree in the SDE solver, not from this class.
    """
    t_scale: float = eqx.field(static=True)
    sigma: Float[Array, ""]

    def __init__(self, t_scale: float, _key: jax.Array, sigma: float):
        self.t_scale = float(t_scale)
        self.sigma = jnp.asarray(sigma, dtype=jnp.float32)

    def diffusion(self, _t, z, _args: Optional[Any] = None) -> Float[Array, "D"]:
        return self.sigma * jnp.ones_like(z)
