"""
SIAR mechanical prior.

Defines:
    - state space: (S, I, A, R)
    - flows: incidence, recovery
    - RHS construction via flows

Compartments:
    S : susceptible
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


class PriorSiar(CompartmentModelBase):
    """
    SIAR prior

    Kinetic parameter parameterisation is determined by
    choices in config that calls function in
    src/priors/kinetic_params.py
    """
    beta_I:   eqx.Module # symptomatic
    beta_A:   eqx.Module # asymptomatic
    gamma_I:  eqx.Module
    gamma_A:  eqx.Module
    prob_symptom: eqx.Module # prob of symptomatic

    def __init__(self,
                 N: float,
                 key: jax.Array,
                 beta_I:   eqx.Module | None = None,
                 beta_A:   eqx.Module | None = None,
                 gamma_I:  eqx.Module | None = None,
                 gamma_A:  eqx.Module | None = None,
                 prob_symptom: eqx.Module | None = None,
                 ):
        super().__init__(N=N)
        beta_I_key, beta_A_key, gamma_I_key, gamma_A_key, prob_key = jax.random.split(key, 5)

        self.require_kinetic_models(
            "PriorSiar",
            beta_I=beta_I,
            beta_A=beta_A,
            gamma_I=gamma_I,
            gamma_A=gamma_A,
            prob_symptom=prob_symptom,
        )

        self.beta_I   = self.instantiate_kinetic(beta_I,   beta_I_key)
        self.beta_A   = self.instantiate_kinetic(beta_A,   beta_A_key)
        self.gamma_I  = self.instantiate_kinetic(gamma_I,  gamma_I_key)
        self.gamma_A  = self.instantiate_kinetic(gamma_A,  gamma_A_key)
        self.prob_symptom = self.instantiate_kinetic(prob_symptom, prob_key)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        return {
        "beta_I"   : self.beta_I(),
        "beta_A"   : self.beta_A(),
        "gamma_I"  : self.gamma_I(),
        "gamma_A"  : self.gamma_A(),
        "prob_symptom" : self.prob_symptom(),
    }


    def base_flows(self,
                t : Float[Array, ""],
                z : Float[Array, "4"],
                _args: Optional[Any]= None,
                kinetic: Optional[tuple] = None,
                )-> tuple[Float[Array, ""], ...]:
        """
        outputs SIAR prior compartment flows
        """
        if kinetic is None:
            kinetic = (self.beta_I(), self.beta_A(),
                       self.gamma_I(), self.gamma_A(), self.prob_symptom())
        beta_I_t, beta_A_t, gamma_I_t, gamma_A_t, prob_symptom = kinetic
        S,  I, A, _ = z
        incidence_I    = (beta_I_t/self.N)  * S * I
        incidence_A    = (beta_A_t/self.N)  * S * A
        incidence_tot  = (incidence_I + incidence_A)
        incidence_p    =  prob_symptom      *  incidence_tot
        incidence_notp = (1.0-prob_symptom) *  incidence_tot

        recovery_I     =  gamma_I_t  * I
        recovery_A     =  gamma_A_t  * A

        return incidence_p, incidence_notp,  recovery_I, recovery_A


    def rhs( self,
                _t: Float[Array, ""],
                _z: Float[Array, "4"],
                _args: Optional[Any],
                incidence_p: Float[Array, ""],
                incidence_notp: Float[Array, ""],
                recovery_I: Float[Array, ""],
                recovery_A: Float[Array, ""],
                ) -> Float[Array, "4"] :
        """
        constructs derivs
        """
        incidence_tot = incidence_p  + incidence_notp
        dS = - incidence_tot
        dI =   incidence_p     -  recovery_I
        dA =   incidence_notp  -  recovery_A
        dR =   recovery_I      +  recovery_A
        return jnp.stack([dS, dI, dA, dR])


    @property
    def state_names(self,)-> tuple[str,...]:
        """
        useful for plotting and logging
        """
        return ("S","I","A","R")
