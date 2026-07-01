"""
SEIAR mechanical prior with time-varying transmission rates.

Defines:
    - state space: (S, E, I, A, R)
    - flows: incidence, progression (symptomatic/asymptomatic), recovery
    - RHS construction via flows

Compartments:
    S : susceptible
    E : exposed
    I : infected (symptomatic)
    A : infected (asymptomatic)
    R : removed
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


class PriorSeiar(CompartmentModelBase):
    """
    General SEIAR prior.
    beta_I and beta_A are time-varying, parameterised by learned modules.
    """
    beta_I_model:   eqx.Module
    beta_A_model:   eqx.Module
    gamma_I_model:  eqx.Module
    gamma_A_model:  eqx.Module
    sigma_model:    eqx.Module
    prob_sym_model: eqx.Module

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_I_model:   eqx.Module | None = None,
                 beta_A_model:   eqx.Module | None = None,
                 gamma_I_model:  eqx.Module | None = None,
                 gamma_A_model:  eqx.Module | None = None,
                 sigma_model:    eqx.Module | None = None,
                 prob_sym_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)

        sigma_key, gamma_I_key, gamma_A_key, prob_key, beta_I_key, beta_A_key = (
            jax.random.split(key, 6)
        )

        self.require_kinetic_models(
            "PriorSeiar",
            beta_I_model=beta_I_model,
            beta_A_model=beta_A_model,
            gamma_I_model=gamma_I_model,
            gamma_A_model=gamma_A_model,
            sigma_model=sigma_model,
            prob_sym_model=prob_sym_model,
        )

        self.beta_I_model   = self.instantiate_kinetic(beta_I_model,   self.t_scale, beta_I_key)
        self.beta_A_model   = self.instantiate_kinetic(beta_A_model,   self.t_scale, beta_A_key)
        self.gamma_I_model  = self.instantiate_kinetic(gamma_I_model,  self.t_scale, gamma_I_key)
        self.gamma_A_model  = self.instantiate_kinetic(gamma_A_model,  self.t_scale, gamma_A_key)
        self.sigma_model    = self.instantiate_kinetic(sigma_model,    self.t_scale, sigma_key)
        self.prob_sym_model = self.instantiate_kinetic(prob_sym_model, self.t_scale, prob_key)

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta_I":   self.beta_I_model(t0),
            "beta_A":   self.beta_A_model(t0),
            "gamma_I":  self.gamma_I_model(t0),
            "gamma_A":  self.gamma_A_model(t0),
            "prob_sym": self.prob_sym_model(t0),
            "sigma":    self.sigma_model(t0),
        }

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "5"],
                   _args: Optional[Any] = None,
                   kinetic: Optional[tuple] = None,
                   ) -> tuple[Float[Array, ""], ...]:
        if kinetic is None:
            kinetic = (self.beta_I_model(t), self.beta_A_model(t),
                       self.gamma_I_model(t), self.gamma_A_model(t),
                       self.prob_sym_model(t), self.sigma_model(t))
        beta_I_t, beta_A_t, gamma_I_t, gamma_A_t, prob_sym, sigma_t = kinetic
        S, E, I, A, _ = z

        incidence_I   = (beta_I_t / self.N) * S * I
        incidence_A   = (beta_A_t / self.N) * S * A
        incidence_tot =  incidence_I + incidence_A

        incubation    =  sigma_t * E
        incubat_p     =  prob_sym       * incubation
        incubat_notp  = (1.0 - prob_sym) * incubation

        recovery_I    =  gamma_I_t * I
        recovery_A    =  gamma_A_t * A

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
