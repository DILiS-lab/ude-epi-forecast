"""
SIRS mechanical prior.

Defines:
    - state space: (S, I, R)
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

class PriorSirs(CompartmentModelBase):
    """
    General Sirs prior
    # omega ; waning immunity rate (R - S )
    """
    # Sirs parameters
    beta_raw:  Float[Array, ""]
    gamma_raw: Float[Array, ""]
    omega_raw: Float[Array,""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: Optional[jax.Array] = None,
                 beta_init : float = 0.15,
                 gamma_init: float = 0.1,
                 omega_init: float = 0.2):
        super().__init__(N=N, t_scale=t_scale)
        self.beta_raw  = CompartmentModelBase.inverse_softplus(beta_init)
        self.gamma_raw = CompartmentModelBase.inverse_softplus(gamma_init)
        self.omega_raw = CompartmentModelBase.inverse_softplus(omega_init)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        return {
        "beta": self.beta,
        "gamma": self.gamma,
        "omega": self.omega,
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
    def omega(self) -> Float[Array, ""]:
        """
        Ensures trainable sigma stays positive
        """
        omega = jax.nn.softplus(self.omega_raw)
        #omega = jax.nn.sigmoid(self.omega_raw)
        return  omega


    def base_flows( self,
                    _t : Float[Array, ""],
                    z : Float[Array, "3"],
                    _args:Optional[Any]= None,
                    ) -> FlowTuple:
        """
        outputs untrained Sirs compartment flows
        """
        S, I, R = z
        incidence       = (self.beta/self.N)  * S * I
        recovery        =  self.gamma     * I
        waning_immunity =  self.omega     * R
        return incidence, waning_immunity, recovery



    def rhs( self,
                _t: Float[Array, ""],
                _z: Float[Array, "3"],
                _args: Optional[Any],
                incidence: Float[Array, ""],
                waning_immunity : Float[Array, ""],
                recovery: Float[Array, ""],
                ) -> Float[Array, "3"]:
        """
        constructs SIRS derivs
        """
        dS = - incidence  + waning_immunity
        dI =   incidence  - recovery
        dR =   recovery   - waning_immunity
        return jnp.stack([dS, dI, dR])


    @property
    def state_names(self,)-> tuple[str, ...]:
        """
        useful for plotting and logging
        """
        return ("S","I","R")

    @property
    def state_dim(self)->int:
        """
        useful for automation of nn construction
        """
        return len(self.state_names)
