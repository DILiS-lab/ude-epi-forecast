"""
SIRV mechanical prior.

Defines:
    - state space: (S, I, R, V)
    - flows: incidence, recovery, vaccination
    - RHS construction via flows
    - state names: S, I, R, V
    - dim(latent) = 4

Susceptibles move to V at a time-varying vaccination rate (nu_model).
V is treated as a fully protected absorbing state (no waning immunity).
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


class PriorSirv(CompartmentModelBase):
    """
    General SIRV prior.
    beta and nu are time-varying, each parameterised by a learned module.
    """
    beta_model:   eqx.Module
    nu_model:     eqx.Module
    gamma_raw:    Float[Array, ""]
    nu_scale_raw: Float[Array, ""]  # sigmoid → ≈0 at init; prevents vaccination depleting S immediately

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 nu_model:   eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        gamma_key, beta_key, nu_key, nu_scale_key = jax.random.split(key, 4)
        self.gamma_raw    = jax.random.normal(gamma_key)
        self.nu_scale_raw = jax.random.normal(nu_scale_key) - 5.0  # sigmoid(-5) ≈ 0.007
        if beta_model is not None:
            self.beta_model = (
                hydra.utils.instantiate(beta_model, t_scale=self.t_scale, key=beta_key)
                if isinstance(beta_model, DictConfig) else beta_model
            )
        else:
            raise ValueError("PriorSirv requires a beta_model in prior_cfg")
        if nu_model is not None:
            self.nu_model = (
                hydra.utils.instantiate(nu_model, t_scale=self.t_scale, key=nu_key)
                if isinstance(nu_model, DictConfig) else nu_model
            )
        else:
            raise ValueError("PriorSirv requires a nu_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "nu":    self.nu_model(t0),
            "gamma": self.gamma,
        }

    @property
    def gamma(self) -> Float[Array, ""]:
        """Recovery rate (0.05, 0.8) — same bounds as SIR; was softplus → unbounded."""
        return 0.05 + 0.75 * jax.nn.sigmoid(self.gamma_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "4"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, I, _, _ = z
        beta_t      = self.beta_model(t)
        # scale nu so vaccination ≈ 0 at init (wave 1 had no vaccines)
        # nu_scale_raw init at -5 → sigmoid ≈ 0.007 → nu_eff ≈ 0
        nu_t        = self.nu_model(t) * jax.nn.sigmoid(self.nu_scale_raw)
        incidence   = (beta_t / self.N) * S * I
        recovery    = self.gamma * I
        vaccination = nu_t * S
        return incidence, recovery, vaccination

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "4"],
               _args: Optional[Any],
               incidence:   Float[Array, ""],
               recovery:    Float[Array, ""],
               vaccination: Float[Array, ""],
               ) -> Float[Array, "4"]:
        dS = -incidence   - vaccination
        dI =  incidence   - recovery
        dR =  recovery
        dV =  vaccination
        return jnp.stack([dS, dI, dR, dV])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "I", "R", "V")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
