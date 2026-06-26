"""
SEIAR mechanical prior with time-varying transmission rates.

Defines:
    - state space: (S, E, I, A, R)
    - flows: incidence, progression (symptomatic/asymptomatic), recovery
    - RHS construction via flows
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

# types
FlowTuple = tuple[Float[Array, ""], ...]


class PriorSeiar(CompartmentModelBase):
    """
    General SEIAR prior.
    beta_I and beta_A are time-varying, parameterised by learned modules.
    """
    beta_I_model: eqx.Module
    beta_A_model: eqx.Module
    gamma_I_raw:  Float[Array, ""]
    gamma_A_raw:  Float[Array, ""]
    sigma_raw:    Float[Array, ""]
    prob_sym_raw: Float[Array, ""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_I_model: eqx.Module | None = None,
                 beta_A_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)

        sigma_key, gamma_I_key, gamma_A_key, prob_key, beta_I_key, beta_A_key = (
            jax.random.split(key, 6)
        )

        self.sigma_raw    = jax.random.normal(sigma_key)
        self.gamma_I_raw  = jax.random.normal(gamma_I_key)
        self.gamma_A_raw  = jax.random.normal(gamma_A_key)
        self.prob_sym_raw = jax.random.normal(prob_key)

        if beta_I_model is not None:
            self.beta_I_model = (
                hydra.utils.instantiate(beta_I_model, t_scale=self.t_scale, key=beta_I_key)
                if isinstance(beta_I_model, DictConfig) else beta_I_model
            )
        else:
            raise ValueError("PriorSeiar requires a beta_I_model in prior_cfg")

        if beta_A_model is not None:
            self.beta_A_model = (
                hydra.utils.instantiate(beta_A_model, t_scale=self.t_scale, key=beta_A_key)
                if isinstance(beta_A_model, DictConfig) else beta_A_model
            )
        else:
            raise ValueError("PriorSeiar requires a beta_A_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta_I":   self.beta_I_model(t0),
            "beta_A":   self.beta_A_model(t0),
            "gamma_I":  self.gamma_I,
            "gamma_A":  self.gamma_A,
            "prob_sym": self.prob_sym,
            "sigma":    self.sigma,
        }

    @property
    def gamma_I(self) -> Float[Array, ""]:
        gamma_min, gamma_max = 0.01, 0.5
        return gamma_min + (gamma_max - gamma_min) * jax.nn.sigmoid(self.gamma_I_raw)

    @property
    def gamma_A(self) -> Float[Array, ""]:
        gamma_min, gamma_max = 0.01, 0.5
        return gamma_min + (gamma_max - gamma_min) * jax.nn.sigmoid(self.gamma_A_raw)

    @property
    def sigma(self) -> Float[Array, ""]:
        return jax.nn.sigmoid(self.sigma_raw)

    @property
    def prob_sym(self) -> Float[Array, ""]:
        return jax.nn.sigmoid(self.prob_sym_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "5"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, E, I, A, _ = z

        beta_I_t = self.beta_I_model(t)
        beta_A_t = self.beta_A_model(t)

        incidence_I   = (beta_I_t / self.N) * S * I
        incidence_A   = (beta_A_t / self.N) * S * A
        incidence_tot =  incidence_I + incidence_A

        incubation    =  self.sigma * E
        incubat_p     =  self.prob_sym       * incubation
        incubat_notp  = (1.0 - self.prob_sym) * incubation

        recovery_I    =  self.gamma_I * I
        recovery_A    =  self.gamma_A * A

        return incidence_tot, incubat_p, incubat_notp, recovery_I, recovery_A

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "5"],
               _args: Optional[Any],
               incidence_tot: Float[Array, ""],
               incubat_p:     Float[Array, ""],
               incubat_notp:  Float[Array, ""],
               recovery_I:    Float[Array, ""],
               recovery_A:    Float[Array, ""],
               ) -> Float[Array, "5"]:
        incubation_tot = incubat_p + incubat_notp
        dS = - incidence_tot
        dE =   incidence_tot  - incubation_tot
        dI =   incubat_p      - recovery_I
        dA =   incubat_notp   - recovery_A
        dR =   recovery_I     + recovery_A
        return jnp.stack([dS, dE, dI, dA, dR])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "E", "I", "A", "R")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
