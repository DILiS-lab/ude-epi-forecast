"""
script to log transform a UDE
"""
from __future__ import annotations
from abc import abstractmethod
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
import equinox as eqx


class ModelTransform(eqx.Module):
    """
    Base class for coordinate tranformations of models

    z:= physical state
    u:= transformed state

    u  = T(z)
    z  = T^{-1}(u)

    then (pushwforward)
    du/dt = J_{T}(z)   @ dz/dt
    and (pullback)
    dz/dt = J_{T^{-1}}(u) @ du/dt

    """
    eps: float = eqx.field(static=True, default = 1e-8)

    @abstractmethod
    def encode(self,
               z: Float[Array, "..."],
               ) -> Float[Array,"..."]:
        """
        general transformation on coordinates
        """
        raise NotImplementedError

    @abstractmethod
    def decode(self,
               u: Float[Array, "..."],
               ) -> Float[Array,"..."]:
        """
        general transformation on coordinates
        """
        raise NotImplementedError


    def jacob_encode(self,
                     z: Float[Array, "..."],
                     ) -> Float[Array,"..."]:
        """
        Calculate the Jacobian  on z
        z ->  u ->  J_{T}(z)
        """
        return jax.jacfwd(self.encode)(z)


    def jacob_decode(self,
                     u: Float[Array, "D"],
                     ) -> Float[Array,"..."]:
        """
        Calculate the inverse Jacobian on z
        u -> z -> J_{T^{-1}}(z)
        """
        return jax.jacfwd(self.decode)(u)


    def pushforward(self,
                    z: Float[Array,"D"],
                    dzdt: Float[Array,"D"])->Float[Array,"D"]:
        """
        z -> u -> du/dt  (fallback: uses full jacfwd — override for diagonal transforms)
        """
        dudt = self.jacob_encode(z) @ dzdt
        return dudt

    def pullback(self,
                 u: Float[Array,"D"],
                 dudt: Float[Array,"D"]) -> Float[Array,"D"]:
        """
        u -> z -> dz/dt  (fallback: uses full jacfwd — override for diagonal transforms)
        """
        dzdt = self.jacob_decode(u) @ dudt
        return dzdt


class IdentityTransform(ModelTransform):
    """
    No transformation — encode/decode are identity, Jacobian is I.
    """
    def encode(self, z: Float[Array, "D"]) -> Float[Array, "D"]:
        return z

    def decode(self, u: Float[Array, "D"]) -> Float[Array, "D"]:
        return u

    def pushforward(self,
                    z: Float[Array, "D"],
                    dzdt: Float[Array, "D"]) -> Float[Array, "D"]:
        # J = I  =>  du/dt = dz/dt
        return dzdt

    def pullback(self,
                 u: Float[Array, "D"],
                 dudt: Float[Array, "D"]) -> Float[Array, "D"]:
        # J^{-1} = I  =>  dz/dt = du/dt
        return dudt


class LogTransform(ModelTransform):
    """
    Full log transform: u = log(z + eps), z = exp(u).

    Jacobian of encode is diagonal: J_ii = 1 / (z_i + eps).
    pushforward / pullback are overridden to avoid computing the full D×D
    Jacobian via jacfwd at every ODE step.
    """

    def encode(self, z: Float[Array, "..."]) -> Float[Array, "..."]:
        u = jnp.log(z + self.eps)
        return u

    def decode(self, u: Float[Array, "..."]) -> Float[Array, "..."]:
        z = jnp.exp(u)
        return z

    def pushforward(self,
                    z: Float[Array, "D"],
                    dzdt: Float[Array, "D"]) -> Float[Array, "D"]:
        # J = diag(1/(z+eps))  =>  du/dt = dz/dt / (z + eps)
        dudt = dzdt / (z + self.eps)
        return dudt

    def pullback(self,
                 u: Float[Array, "D"],
                 dudt: Float[Array, "D"]) -> Float[Array, "D"]:
        # J^{-1} = diag(exp(u))  =>  dz/dt = exp(u) * du/dt
        dzdt = self.decode(u) * dudt
        return dzdt


class IndexedLogTransform(ModelTransform):
    """
    Log transform applied only to selected indices.
    """
    idx: tuple[int, ...] = eqx.field(static=True, default=())

    def encode(self,
               z: Float[Array,"..."],
               )-> Float[Array,"..."]:
        """
        Log transform of chosen component
        """
        idx = jnp.asarray(self.idx)
        return z.at[idx].set(jnp.log(z[idx] + self.eps))

    def decode(self,
               u: Float[Array,"..."],
               )-> Float[Array,"..."]:
        """
        Inverse transform of chosen component
        """
        idx = jnp.asarray(self.idx)
        return u.at[idx].set(jnp.exp(u[idx]))

    def pushforward(self,
                    z: Float[Array,"..."],
                    dzdt: Float[Array,"D"],
                    )-> Float[Array,"D"]:
        """
        diagonal transformation
        """
        idx = jnp.asarray(self.idx)
        return dzdt.at[idx].set(dzdt[idx] / (z[idx] + self.eps))

    def pullback(self,
                 u: Float[Array,"..."],
                 dudt: Float[Array,"D"])-> Float[Array,"D"]:
        """
        diagonal transformation
        """
        z   = self.decode(u)
        idx = jnp.asarray(self.idx)
        return dudt.at[idx].set(z[idx] * dudt[idx])

TRANSFORM_REGISTRY = {
        "identity": IdentityTransform,
        "LogTransform": LogTransform,
        "IndexedLogTransform": IndexedLogTransform,
    }
