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


class PriorSepiar(CompartmentModelBase):
    """
    General SEPIAR prior.

    """
    beta_I_model: eqx.Module
    beta_A_model: eqx.Module
    beta_P_model: eqx.Module

    kappa_raw:    Float[Array, ""]
    sigma_raw:    Float[Array, ""]
    gamma_I_raw:  Float[Array, ""]
    gamma_A_raw:  Float[Array, ""]
    prob_sym_raw: Float[Array, ""]

    def __init__(self,
                N: float,
                t_scale: float,
                key: jax.Array,
                beta_I_model: eqx.Module | None = None,
                beta_A_model: eqx.Module | None = None,
                beta_P_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)

        sigma_key, gamma_I_key, gamma_A_key,  prob_key, kappa_key, beta_I_key, beta_A_key, beta_P_key = (
            jax.random.split(key, 8)
        )

        self.prob_sym_raw = jax.random.normal(prob_key)
        self.gamma_A_raw  = jax.random.normal(gamma_A_key)
        self.gamma_I_raw  = jax.random.normal(gamma_I_key)
        self.kappa_raw    = jax.random.normal(kappa_key)
        self.sigma_raw    = jax.random.normal(sigma_key)


        if beta_I_model is not None:
            self.beta_I_model = (
                hydra.utils.instantiate(beta_I_model, t_scale=self.t_scale, key=beta_I_key)
                if isinstance(beta_I_model, DictConfig) else beta_I_model
            )
        else:
            raise ValueError("PriorSepiar requires a beta_I_model in prior_cfg")

        if beta_A_model is not None:
            self.beta_A_model = (
                hydra.utils.instantiate(beta_A_model, t_scale=self.t_scale, key=beta_A_key)
                if isinstance(beta_A_model, DictConfig) else beta_A_model
            )
        else:
            raise ValueError("PriorSepiar requires a beta_A_model in prior_cfg")

        if beta_P_model is not None:
            self.beta_P_model = (
                hydra.utils.instantiate(beta_P_model, t_scale=self.t_scale, key=beta_P_key)
                if isinstance(beta_P_model, DictConfig) else beta_P_model
            )
        else:
            raise ValueError("PriorSepiar requires a beta_P_model in prior_cfg")

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta_I":   self.beta_I_model(t0),
            "beta_A":   self.beta_A_model(t0),
            "beta_P":   self.beta_P_model(t0),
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
    def kappa(self) -> Float[Array, ""]:
        kappa_min, kappa_max = 0.01, 1.0
        kappa = (kappa_min
                 + (kappa_max - kappa_min) * jax.nn.sigmoid(self.kappa_raw))
        return kappa


    @property
    def prob_sym(self) -> Float[Array, ""]:
        return jax.nn.sigmoid(self.prob_sym_raw)








    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "6"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        S, E, P, I ,A , R = z

        beta_P_t = self.beta_P_model(t)
        beta_I_t = self.beta_I_model(t)
        beta_A_t = self.beta_A_model(t)

        incidence_tot = (
              (beta_P_t / self.N) * S * P
            + (beta_I_t / self.N) * S * I
            + (beta_A_t / self.N) * S * A
            )

        latent_progression = self.sigma * E

        symptomatic_progression = (
            self.prob_sym * self.kappa * P
        )

        asymptomatic_progression = (
            (1.0 - self.prob_sym) * self.kappa * P
        )

        recovery_I = self.gamma_I * I
        recovery_A = self.gamma_A * A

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

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
