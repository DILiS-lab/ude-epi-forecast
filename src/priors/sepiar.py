"""
SEPIAR mechanical prior


Defines:
    - state space: (S, E, P, I, A, R)
    - flows: incidence, latent progression, symptomatic/asymptomatic progression,
             recovery
    - RHS construction via flows ( in base class )

Compartments:
    S : susceptible
    E : exposed (infected but not yet infectious)
    P : presymptomatic infectious
    I : symptomatic infectious
    A : asymptomatic infectious
    R : recovered
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
# pylint: disable=arguments-differ
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
from src.priors.base_compartment_model import CompartmentModelBase


class PriorSepiar(CompartmentModelBase):
    """
   SEPIAR prior.

    Kinetic parameters determined by
    choices in config that calls function in
    src/priors/kinetic_params.py
    """
    beta_I:   eqx.Module
    beta_A:   eqx.Module
    beta_P:   eqx.Module
    kappa:    eqx.Module
    sigma:    eqx.Module
    gamma_I:  eqx.Module
    gamma_A:  eqx.Module
    prob_symptom: eqx.Module

    def __init__(self,
                N: float,
                key: jax.Array,
                beta_I:   eqx.Module | None = None,
                beta_A:   eqx.Module | None = None,
                beta_P:   eqx.Module | None = None,
                kappa:    eqx.Module | None = None,
                sigma:    eqx.Module | None = None,
                gamma_I:  eqx.Module | None = None,
                gamma_A:  eqx.Module | None = None,
                prob_symptom: eqx.Module | None = None,
                 ):
        super().__init__(N=N)

        sigma_key, gamma_I_key, gamma_A_key,  prob_key, kappa_key, beta_I_key, beta_A_key, beta_P_key = (
            jax.random.split(key, 8)
        )

        self.require_kinetic_models(
            "PriorSepiar",
            beta_I=beta_I,
            beta_A=beta_A,
            beta_P=beta_P,
            kappa=kappa,
            sigma=sigma,
            gamma_I=gamma_I,
            gamma_A=gamma_A,
            prob_symptom=prob_symptom,
        )

        self.beta_I   = self.instantiate_kinetic(beta_I,   beta_I_key)
        self.beta_A   = self.instantiate_kinetic(beta_A,   beta_A_key)
        self.beta_P   = self.instantiate_kinetic(beta_P,   beta_P_key)
        self.kappa    = self.instantiate_kinetic(kappa,    kappa_key)
        self.sigma    = self.instantiate_kinetic(sigma,    sigma_key)
        self.gamma_I  = self.instantiate_kinetic(gamma_I,  gamma_I_key)
        self.gamma_A  = self.instantiate_kinetic(gamma_A,  gamma_A_key)
        self.prob_symptom = self.instantiate_kinetic(prob_symptom, prob_key)

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        return {
            "beta_I" :  self.beta_I(),
            "beta_A" :  self.beta_A(),
            "beta_P" :  self.beta_P(),
            "gamma_I":  self.gamma_I(),
            "gamma_A":  self.gamma_A(),
            "sigma"  :  self.sigma(),
            "kappa"  :  self.kappa(),
            "prob_symptom": self.prob_symptom(),
        }


    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "6"],
                   _args: Optional[Any] = None,
                   kinetic: Optional[tuple] = None,
                   ) -> tuple[Float[Array, ""], ...]:
        if kinetic is None:
            kinetic = (self.beta_I(), self.beta_A(), self.beta_P(),
                       self.gamma_I(), self.gamma_A(), self.sigma(),
                       self.kappa(), self.prob_symptom())
        beta_I_t, beta_A_t, beta_P_t, gamma_I_t, gamma_A_t, sigma_t, kappa_t, prob_symptom_t = kinetic
        S, E, P, I ,A , _ = z

        incidence_tot = (
              (beta_P_t / self.N) * S * P
            + (beta_I_t / self.N) * S * I
            + (beta_A_t / self.N) * S * A
            )

        latent_progression = sigma_t * E

        symptomatic_progression = (
            prob_symptom_t * kappa_t * P
        )

        asymptomatic_progression = (
            (1.0 - prob_symptom_t) * kappa_t * P
        )

        recovery_I = gamma_I_t * I
        recovery_A = gamma_A_t * A

        return (incidence_tot,  latent_progression,
                symptomatic_progression ,asymptomatic_progression,
                recovery_I, recovery_A)


    def rhs(
        self,
        _t: Float[Array, ""],
        _z: Float[Array, "6"],
        _args: Optional[Any],
        incidence_tot: Float[Array, ""],
        latent_progression: Float[Array, ""],
        symptomatic_progression: Float[Array, ""],
        asymptomatic_progression: Float[Array, ""],
        recovery_I: Float[Array, ""],
        recovery_A: Float[Array, ""],
    ) -> Float[Array, "6"]:
        """
        derivs
        """

        dS = -incidence_tot
        dE =  incidence_tot - latent_progression

        dP = (
              latent_progression
            - symptomatic_progression
            - asymptomatic_progression
        )

        dI = symptomatic_progression  - recovery_I
        dA = asymptomatic_progression - recovery_A
        dR = recovery_I + recovery_A

        return jnp.stack([dS, dE, dP, dI, dA, dR])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "E","P" ,"I", "A", "R")
