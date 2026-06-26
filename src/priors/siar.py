"""
SIAR mechanical prior.

Defines:
    - state space: (S, I, A, R)
    - flows: incidence, recovery
    - RHS construction via flows

Used by:
    - UDE / NODE models
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
# pylint: disable=arguments-differ
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.priors.base_mechanical_prior import CompartmentModelBase

# types
FlowTuple = tuple[Float[Array, ""], ...]

class PriorSiar(CompartmentModelBase):
    """
    General SIAR prior
    """
    # SIAR parameters
    beta_I_raw   :  Float[Array, ""] # symptomatic
    beta_A_raw   :  Float[Array, ""] # asymptomatic
    gamma_I_raw  :  Float[Array, ""]
    gamma_A_raw  :  Float[Array, ""]
    prob_sym_raw :  Float[Array, ""] # prob of symptomatic

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_I_init : float = 0.15,
                 beta_A_init : float = 0.15,
                 gamma_I_init: float = 0.1,
                 gamma_A_init: float = 0.1,
                 prob_init: float = 0.5,
                 ):
        super().__init__(N=N, t_scale=t_scale)

        self.beta_I_raw  = CompartmentModelBase.inverse_softplus(beta_I_init)
        self.beta_A_raw  = CompartmentModelBase.inverse_softplus(beta_A_init)
        self.gamma_I_raw = CompartmentModelBase.inverse_softplus(gamma_I_init)
        self.gamma_A_raw = CompartmentModelBase.inverse_softplus(gamma_A_init)
        self.prob_sym_raw = CompartmentModelBase.inverse_unit_interval(prob_init)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        return {
        "beta_I"   : self.beta_I,
        "beta_A"   : self.beta_A,
        "gamma_I"  : self.gamma_I,
        "gamma_A"  : self.gamma_A,
        "prob_sym" : self.prob_sym,
    }


    @property
    def beta_I(self) -> Float[Array, ""]:
        """
        Ensures trainable beta stays positive
        """
        beta_I = jax.nn.softplus(self.beta_I_raw)
        #beta = jax.nn.sigmoid(self.beta_raw)
        return beta_I


    @property
    def beta_A(self) -> Float[Array, ""]:
        """
        Ensures trainable beta stays positive
        """
        beta_A = jax.nn.softplus(self.beta_A_raw)
        #beta = jax.nn.sigmoid(self.beta_raw)
        return beta_A

    @property
    def gamma_I(self) -> Float[Array, ""]:
        """
        Ensures trainable gamma stays positive
        """
        gamma_I = jax.nn.softplus(self.gamma_I_raw)
        #gamma = jax.nn.sigmoid(self.gamma_raw)
        return gamma_I

    @property
    def gamma_A(self) -> Float[Array, ""]:
        """
        Ensures trainable gamma stays positive
        """
        gamma_A = jax.nn.softplus(self.gamma_A_raw)
        #gamma = jax.nn.sigmoid(self.gamma_raw)
        return gamma_A

    @property
    def prob_sym(self) -> Float[Array, ""]:
        """
        Ensures trainable probability of symptomatic  stays (0,1) bounded
        """
        prob_sym = CompartmentModelBase.unit_interval(self.prob_sym_raw)
        #sigma = jax.nn.sigmoid(self.sigma_raw)
        return prob_sym


    def base_flows(self,
                _t : Float[Array, ""],
                z : Float[Array, "4"],
                _args: Optional[Any]= None,
                )-> FlowTuple:
        """
        outputs untrained SIAR prior  compartment flows
        """
        S,  I, A, _ = z
        incidence_I    = (self.beta_I/self.N)  * S * I
        incidence_A    = (self.beta_A/self.N)  * S * A
        incidence_tot  = (incidence_I + incidence_A)
        incidence_p    =  self.prob_sym      *  incidence_tot
        incidence_notp = (1.0-self.prob_sym) *  incidence_tot

        recovery_I     =  self.gamma_I  * I
        recovery_A     =  self.gamma_A  * A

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
        constructs SIAR derivs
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

    @property
    def state_dim(self)->int:
        """
        useful for automation of nn construction
        """
        return len(self.state_names)
