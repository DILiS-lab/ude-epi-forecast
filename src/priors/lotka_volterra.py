"""
Lotka Volterra mechanical prior.

Defines:
    - state space: (X, Y)
    - flows: incidence, recovery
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
from src.priors.base_mechanical_prior import CompartmentModelBase


# types
FlowScalar = Float[Array, ""]
FlowTuple = tuple[Float[Array, ""], ...]


class PriorLotkaVolterra(CompartmentModelBase):
    """
    Class for prior Lotka Volterra
    latent state vector z = X,Y
    dX/dt = alpha X - beta X Y
    dY/dt = delta X Y - gamma Y

    N unused but kept for consistency 
    """
    alpha_raw: Float[Array, ""]
    beta_raw : Float[Array, ""]
    delta_raw: Float[Array, ""]
    gamma_raw: Float[Array, ""]

    def __init__(self,
                N: Optional[float] = None,
                t_scale: float = 1.0,
                key: Optional[jax.Array] = None,
                alpha_init: float = 0.1,
                beta_init: float = 0.1,
                delta_init: float = 0.1,
                gamma_init: float = 0.1,
                ):
        super().__init__(N=N,t_scale=t_scale)

        self.alpha_raw  = CompartmentModelBase.inverse_softplus(alpha_init)
        self.beta_raw   = CompartmentModelBase.inverse_softplus(beta_init)
        self.delta_raw  = CompartmentModelBase.inverse_softplus(delta_init)
        self.gamma_raw  = CompartmentModelBase.inverse_softplus(gamma_init)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors 
        """
        return {
            "alpha": self.alpha,
            "beta" : self.beta,
            "delta" : self.delta,
            "gamma": self.gamma,
    }


    @property
    def alpha(self) -> Float[Array, ""]:
        """
        Ensures trainable alpha stays positive 
        """
        alpha = jax.nn.softplus(self.alpha_raw)
        #gamma = jax.nn.sigmoid(self.gamma_raw)
        return alpha


    @property
    def beta(self) -> Float[Array, ""]:
        """
        Ensures trainable alpha stays positive 
        """
        beta = jax.nn.softplus(self.beta_raw)
        #gamma = jax.nn.sigmoid(self.gamma_raw)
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
    def delta(self) -> Float[Array, ""]:
        """
        Ensures trainable delta stays positive 
        """
        delta = jax.nn.softplus(self.delta_raw)
        #gamma = jax.nn.sigmoid(self.gamma_raw)
        return delta
    
    


    def base_flows(self,
                _t: Float[Array, ""],
                z: Float[Array, "2"],
                _args: Optional[Any]= None,
                ) -> FlowTuple:
        """
        flows between compartments
        """
        X,Y = z 

        prey_birth     = self.alpha * X
        prey_death     = self.beta  * X * Y 

        predator_birth = self.delta * X * Y 
        predator_death = self.gamma * Y 

        return prey_birth , prey_death, predator_birth, predator_death


    def rhs(self,
            _t: Float[Array, ""],
            _z: Float[Array, "2"],
            _args: Optional[Any],
            *flows : FlowScalar,
            ) -> Float[Array, "2"]:
        """
        ode equations 
        """
        prey_birth, prey_death, predator_birth, predator_death = flows 

        dxdt = prey_birth     - prey_death
        dydt = predator_birth - predator_death
        
        dzdt = jnp.stack([dxdt , dydt])
        return dzdt
    
        
    @property
    def state_names(self)-> tuple[str,...]:
        """
        useful for plotting and logging 
        """
        return ("X","Y")
    
    @property
    def state_dim(self)->int:
        """
        useful for automation of nn construction 
        """
        return len(self.state_names)