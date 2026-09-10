"""
SEIAR mechanical prior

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
    """
    beta_I:   eqx.Module
    beta_A:   eqx.Module
    gamma_I:  eqx.Module
    gamma_A:  eqx.Module
    sigma:    eqx.Module
    prob_symptom: eqx.Module

    def __init__(self,
                 N: float,
                 key: jax.Array,
                 beta_I:   eqx.Module | None = None,
                 beta_A:   eqx.Module | None = None,
                 gamma_I:  eqx.Module | None = None,
                 gamma_A:  eqx.Module | None = None,
                 sigma:    eqx.Module | None = None,
                 prob_symptom: eqx.Module | None = None,
                 ):
        super().__init__(N=N)

        sigma_key, gamma_I_key, gamma_A_key, prob_key, beta_I_key, beta_A_key = (
            jax.random.split(key, 6)
        )

        self.require_kinetic_models(
            "PriorSeiar",
            beta_I=beta_I,
            beta_A=beta_A,
            gamma_I=gamma_I,
            gamma_A=gamma_A,
            sigma=sigma,
            prob_symptom=prob_symptom,
        )

        self.beta_I   = self.instantiate_kinetic(beta_I,   beta_I_key)
        self.beta_A   = self.instantiate_kinetic(beta_A,   beta_A_key)
        self.gamma_I  = self.instantiate_kinetic(gamma_I,  gamma_I_key)
        self.gamma_A  = self.instantiate_kinetic(gamma_A,  gamma_A_key)
        self.sigma    = self.instantiate_kinetic(sigma,    sigma_key)
        self.prob_symptom = self.instantiate_kinetic(prob_symptom, prob_key)

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        return {
            "beta_I":   self.beta_I(),
            "beta_A":   self.beta_A(),
            "gamma_I":  self.gamma_I(),
            "gamma_A":  self.gamma_A(),
            "prob_symptom": self.prob_symptom(),
            "sigma":    self.sigma(),
        }

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "5"],
                   _args: Optional[Any] = None,
                   kinetic: Optional[tuple] = None,
                   ) -> tuple[Float[Array, ""], ...]:
        if kinetic is None:
            kinetic = (self.beta_I(), self.beta_A(),
                       self.gamma_I(), self.gamma_A(),
                       self.prob_symptom(), self.sigma())
        beta_I_t, beta_A_t, gamma_I_t, gamma_A_t, prob_symptom, sigma_t = kinetic
        S, E, I, A, _ = z

        incidence_I   = (beta_I_t / self.N) * S * I
        incidence_A   = (beta_A_t / self.N) * S * A
        incidence_tot =  incidence_I + incidence_A

        incubation    =  sigma_t * E
        incubat_p     =  prob_symptom       * incubation
        incubat_notp  = (1.0 - prob_symptom) * incubation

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
