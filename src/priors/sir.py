"""
SIR mechanical prior.

Defines:
    - state space: (S, I, R)
    - flows: incidence, recovery
    - RHS(derivs) construction via flows
    - state names : S,I,R
    - dim(latent) = 3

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
import equinox as eqx
import hydra
from omegaconf import DictConfig
from src.priors.base_mechanical_prior import CompartmentModelBase

# types
FlowTuple = tuple[Float[Array, ""], ...]

class PriorSir(CompartmentModelBase):
    """
    General SIR prior 
    """
    # trainable parameters
    gamma_raw: Float[Array, ""]
    beta_model: eqx.Module

    def __init__(self, 
                 N: float,  
                 t_scale: float,
                 key: jax.Array,
                 beta_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N,t_scale=t_scale)        
        gamma_key, beta_key = jax.random.split(key,2)
        self.gamma_raw = jax.random.normal(gamma_key)
        if beta_model is not None:
            self.beta_model = hydra.utils.instantiate(beta_model,t_scale=self.t_scale,
                key=beta_key) if isinstance(beta_model, DictConfig) else beta_model
        else:
            raise ValueError("PriorSeir requires choice for beta parameterisation in prior_cfg")


    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        kinetic dict 
        """
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma,
        }
    
    
    @property
    def gamma(self) -> Float[Array, ""]:
        # (0.05, 0.8) scaled units — keeps R0 > 1 vs typical beta ~1–2
        # was: softplus(gamma_raw) — unbounded above
        return 0.05 + 0.75 * jax.nn.sigmoid(self.gamma_raw)
    

    def base_flows(self,  
                t: Float[Array, ""],
                z: Float[Array, "3"],
                _args: Optional[Any]=None,
                ) -> FlowTuple:  
        """
        outputs untrained compartment flows
        """
        S, I, _ = z
        beta_t = self.beta_model(t)
        incidence   = (beta_t/self.N)  * S * I 
        recovery    =  self.gamma      * I
        return incidence, recovery


    def rhs( self, 
                _t: Float[Array, ""],
                _z: Float[Array, "3"],
                _args: Optional[Any],
                incidence : Float[Array, ""],  
                recovery  : Float[Array, ""]
                ) -> Float[Array, "3"]:
        """
        constructs SIR derivs using preconstructed flows
        """
        dS = - incidence
        dI =   incidence - recovery
        dR =   recovery
        return jnp.stack([dS, dI, dR])
    
    
    @property
    def state_names(self) -> tuple[str, ...]:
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

