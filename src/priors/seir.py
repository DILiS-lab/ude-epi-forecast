"""
SEIR mechanical prior

Defines:
    - state space: (S, E, I, R)
    - flows: incidence, progression, recovery
    - RHS(derivs) construction via flows
    - state names : S,E,I,R
    - dim(latent) = 4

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
from src.priors.base_mechanical_prior import CompartmentModelBase

# types
FlowTuple = tuple[Float[Array, ""], ...]

class PriorSeir(CompartmentModelBase):
    """
    SEIR prior

    Kinetic parameter parameterisation is determinded by
    choices in config that calls function in
    src/models/model_utils
    """
    beta_model:  eqx.Module
    gamma_model: eqx.Module
    sigma_model: eqx.Module

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model : eqx.Module | None = None,
                 gamma_model: eqx.Module | None = None,
                 sigma_model: eqx.Module | None = None,
                 ):
        # Pass to CompartmentModelBase
        super().__init__(N=N,t_scale=t_scale)

        sigma_key, gamma_key, beta_key = jax.random.split(key,3)

        if beta_model is None or gamma_model is None or sigma_model is None:
            raise ValueError("PriorSeir requires beta_model, gamma_model and sigma_model in prior_cfg")

        self.beta_model  = self.instantiate_kinetic(beta_model,  self.t_scale, beta_key)
        self.gamma_model = self.instantiate_kinetic(gamma_model, self.t_scale, gamma_key)
        self.sigma_model = self.instantiate_kinetic(sigma_model, self.t_scale, sigma_key)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        as well as prior agnostic plot labelling & reporting
        """
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma_model(t0),
            "sigma": self.sigma_model(t0),
        }


    # Unused since base_flows now calls gamma_model(t)/sigma_model(t) directly.
    # Kept as a t=0-snapshot accessor pattern in case useful later.
    # @property
    # def gamma(self) -> Float[Array, ""]:
    #     t0 = jnp.asarray(0.0, dtype=jnp.float32)
    #     return self.gamma_model(t0)
    #
    # @property
    # def sigma(self) -> Float[Array, ""]:
    #     t0 = jnp.asarray(0.0, dtype=jnp.float32)
    #     return self.sigma_model(t0)


    def base_flows(self,
                    t: Float[Array, ""],
                    z: Float[Array, "4"],
                    _args: Optional[Any]=None,) -> FlowTuple:
        """
        Returns untrained compartment flows
        """
        S, E, I, _ = z
        incidence   =  self.beta_model(t)  / self.N * S * I
        progression =  self.sigma_model(t) * E
        recovery    =  self.gamma_model(t) * I
        return incidence, progression, recovery



    def rhs(self,
                _t: Float[Array, ""],
                _z: Float[Array, "4"],
                _args: Optional[Any],
                incidence  : Float[Array, ""],
                progression: Float[Array, ""],
                recovery   : Float[Array, ""],
                  ) -> Float[Array, "4"]:
        """
        constructs SEIR derivs using preconstructed flows
        """
        dS = - incidence
        dE =   incidence   - progression
        dI =   progression - recovery
        dR =   recovery
        dz = jnp.stack([dS, dE, dI, dR])
        return dz


    @property
    def state_names(self)-> tuple[str, ...]:
        """
        useful for plotting and logging
        """
        return ("S","E","I","R")


    @property
    def state_dim(self)->int:
        """
        useful for automation of nn construction
        """
        return len(self.state_names)
