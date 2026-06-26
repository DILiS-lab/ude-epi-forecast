"""
SIRD mechanical prior.

Defines:
    - state space: (S, I, R, D)
    - flows: incidence, recovery, death
    - RHS construction via flows
    - state names: S, I, R, D
    - dim(latent) = 4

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


class PriorSird(CompartmentModelBase):
    """
    General SIRD prior.
    beta is time-varying, parameterised by a learned module.
    """
    beta_model: eqx.Module
    gamma_raw: Float[Array, ""]
    delta_raw: Float[Array, ""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        gamma_key, delta_key, beta_key = jax.random.split(key, 3)
        self.gamma_raw = jax.random.normal(gamma_key)
        self.delta_raw = jax.random.normal(delta_key) - 3.0  # shift so delta << gamma at init
        if beta_model is not None:
            self.beta_model = (
                hydra.utils.instantiate(beta_model, t_scale=self.t_scale, key=beta_key)
                if isinstance(beta_model, DictConfig) else beta_model
            )
        else:
            raise ValueError("PriorSird requires a beta_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma,
            "delta": self.delta,
        }

    @property
    def gamma(self) -> Float[Array, ""]:
        """Recovery rate (0.05, 0.8) — same bounds as SIR to prevent gamma+delta > beta → R0 < 1."""
        return 0.05 + 0.75 * jax.nn.sigmoid(self.gamma_raw)

    @property
    def delta(self) -> Float[Array, ""]:
        """Death rate, softplus of init-shifted raw so delta << gamma at start."""
        return jax.nn.softplus(self.delta_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "4"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, I, _, _ = z
        beta_t    = self.beta_model(t)
        incidence = (beta_t / self.N) * S * I
        recovery  = self.gamma * I
        death     = self.delta * I
        return incidence, recovery, death

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "4"],
               _args: Optional[Any],
               incidence: Float[Array, ""],
               recovery:  Float[Array, ""],
               death:     Float[Array, ""],
               ) -> Float[Array, "4"]:
        dS = -incidence
        dI =  incidence - recovery - death
        dR =  recovery
        dD =  death
        return jnp.stack([dS, dI, dR, dD])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "I", "R", "D")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
