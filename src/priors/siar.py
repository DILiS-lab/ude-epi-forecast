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
    beta_I_model:   eqx.Module # symptomatic
    beta_A_model:   eqx.Module # asymptomatic
    gamma_I_model:  eqx.Module
    gamma_A_model:  eqx.Module
    prob_sym_model: eqx.Module # prob of symptomatic

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_I_model:   eqx.Module | None = None,
                 beta_A_model:   eqx.Module | None = None,
                 gamma_I_model:  eqx.Module | None = None,
                 gamma_A_model:  eqx.Module | None = None,
                 prob_sym_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        beta_I_key, beta_A_key, gamma_I_key, gamma_A_key, prob_key = jax.random.split(key, 5)

        self.require_kinetic_models(
            "PriorSiar",
            beta_I_model=beta_I_model,
            beta_A_model=beta_A_model,
            gamma_I_model=gamma_I_model,
            gamma_A_model=gamma_A_model,
            prob_sym_model=prob_sym_model,
        )

        self.beta_I_model   = self.instantiate_kinetic(beta_I_model,   self.t_scale, beta_I_key)
        self.beta_A_model   = self.instantiate_kinetic(beta_A_model,   self.t_scale, beta_A_key)
        self.gamma_I_model  = self.instantiate_kinetic(gamma_I_model,  self.t_scale, gamma_I_key)
        self.gamma_A_model  = self.instantiate_kinetic(gamma_A_model,  self.t_scale, gamma_A_key)
        self.prob_sym_model = self.instantiate_kinetic(prob_sym_model, self.t_scale, prob_key)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
        "beta_I"   : self.beta_I_model(t0),
        "beta_A"   : self.beta_A_model(t0),
        "gamma_I"  : self.gamma_I_model(t0),
        "gamma_A"  : self.gamma_A_model(t0),
        "prob_sym" : self.prob_sym_model(t0),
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
            kinetic = (self.beta_I_model(t), self.beta_A_model(t),
                       self.gamma_I_model(t), self.gamma_A_model(t), self.prob_sym_model(t))
        beta_I_t, beta_A_t, gamma_I_t, gamma_A_t, prob_sym = kinetic
        S,  I, A, _ = z
        incidence_I    = (beta_I_t/self.N)  * S * I
        incidence_A    = (beta_A_t/self.N)  * S * A
        incidence_tot  = (incidence_I + incidence_A)
        incidence_p    =  prob_sym      *  incidence_tot
        incidence_notp = (1.0-prob_sym) *  incidence_tot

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
