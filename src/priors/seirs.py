"""
SEIRS mechanical prior.

Defines:
    - state space: (S, E, I, R)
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
FlowScalar = Float[Array, ""]
FlowTuple = tuple[Float[Array, ""], ...]


class PriorSeirs(CompartmentModelBase):
    """
    General SEIRS prior 
    """
    # SEIRS kinetic parameters
    beta_raw:  Float[Array, ""]
    gamma_raw: Float[Array, ""]
    sigma_raw: Float[Array, ""]
    omega_raw: Float[Array, ""]
    
    def __init__(self,
                 N: float,
                 t_scale:float,
                 key: Optional[jax.Array] = None,
                 beta_init : float = 0.15,
                 gamma_init: float = 0.1,
                 sigma_init: float = 0.2,
                 omega_init: float = 0.2,):
        super().__init__(N=N, t_scale=t_scale)

        self.beta_raw  = CompartmentModelBase.inverse_softplus(beta_init)
        self.gamma_raw = CompartmentModelBase.inverse_softplus(gamma_init)
        self.sigma_raw = CompartmentModelBase.inverse_softplus(sigma_init)
        self.omega_raw = CompartmentModelBase.inverse_softplus(omega_init)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors 
        """
        return {
        "beta": self.beta,
        "gamma": self.gamma,
        "sigma": self.sigma,
        "omega" : self.omega,
    }
    

    @property
    def beta(self) -> Float[Array, ""]:
        """
        Ensures trainable beta stays positive
        """
        beta = jax.nn.softplus(self.beta_raw)
        #beta = jax.nn.sigmoid(self.beta_raw)
        return beta
    
    @property
    def gamma(self) -> Float[Array, ""]:
        """
        Ensures trainable gamma stays positive 
        """
        gamma = jax.nn.softplus(self.gamma_raw)
        #gamma = jax.nn.sigmoid(self.gamma_raw)
        return gamma
    
    @property
    def sigma(self) -> Float[Array, ""]:
        """
        Ensures trainable sigma stays positive 
        """
        sigma = jax.nn.softplus(self.sigma_raw)
        #sigma = jax.nn.sigmoid(self.sigma_raw)
        return sigma
    
    @property
    def omega(self) -> Float[Array, ""]:
        """
        Ensures trainable omega stays positive 
        """
        omega = jax.nn.softplus(self.omega_raw)
        #sigma = jax.nn.sigmoid(self.sigma_raw)
        return omega
    

    
    def base_flows(self,  
                _t: Float[Array, ""],
                z: Float[Array, "4"],
                _args:Optional[Any] = None,
                )->FlowTuple:  
        """
        outputs untrained SEIRS prior  compartment flows
        """
        S, E, I, R = z
        incidence    = (self.beta/self.N)  * S * I 
        progression  =  self.sigma     * E
        waning_immun =  self.omega     * R
        recovery     =  self.gamma     * I
        return incidence, progression, waning_immun, recovery 



    def rhs( self, 
                _t: Float[Array, ""],
                _z: Float[Array, "4"],
                _args: Optional[Any],
                incidence: Float[Array, ""],  
                progression: Float[Array, ""],
                waning_immun: Float[Array, ""],
                recovery: Float[Array, ""],
                ) -> Float[Array, "4"]:
        """
        constructs SEIRS derivs
        """
        dS = - incidence   + waning_immun
        dE =   incidence   - progression
        dI =   progression - recovery
        dR =   recovery    - waning_immun
        return jnp.stack([dS, dE, dI, dR])
    
    
    @property
    def state_names(self,)-> tuple[str, ...]:
        """
        useful for plotting and logging 
        """
        return ("S","E","I","R" )
    
    
    @property
    def state_dim(self)->int:
        """
        useful for automation of nn construction 
        """
        return len(self.state_names)
