"""
SEIRS mechanical prior.

Defines:
    - state space: (S, E, I, R)
    - flows: incidence, recovery
    - RHS construction via flows

Compartments:
    S : susceptible
    E : exposed
    I : infected
    R : removed (waning immunity returns to S)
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


class PriorSeirs(CompartmentModelBase):
    """
    General SEIRS prior

    Kinetic parameter parameterisation is determined by
    choices in config that calls function in
    src/priors/kinetic_params.py
    """
    beta_model:  eqx.Module
    gamma_model: eqx.Module
    sigma_model: eqx.Module
    omega_model: eqx.Module

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model:  eqx.Module | None = None,
                 gamma_model: eqx.Module | None = None,
                 sigma_model: eqx.Module | None = None,
                 omega_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        beta_key, gamma_key, sigma_key, omega_key = jax.random.split(key, 4)

        self.require_kinetic_models(
            "PriorSeirs", beta_model=beta_model, gamma_model=gamma_model,
            sigma_model=sigma_model, omega_model=omega_model)

        self.beta_model  = self.instantiate_kinetic(beta_model,  self.t_scale, beta_key)
        self.gamma_model = self.instantiate_kinetic(gamma_model, self.t_scale, gamma_key)
        self.sigma_model = self.instantiate_kinetic(sigma_model, self.t_scale, sigma_key)
        self.omega_model = self.instantiate_kinetic(omega_model, self.t_scale, omega_key)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
        "beta":  self.beta_model(t0),
        "gamma": self.gamma_model(t0),
        "sigma": self.sigma_model(t0),
        "omega": self.omega_model(t0),
    }


    def base_flows(self,
                t: Float[Array, ""],
                z: Float[Array, "4"],
                _args:Optional[Any] = None,
                kinetic: Optional[tuple] = None,
                )->tuple[Float[Array, ""], ...]:
        """
        outputs untrained SEIRS prior  compartment flows
        """
        if kinetic is None:
            kinetic = (self.beta_model(t), self.gamma_model(t),
                       self.sigma_model(t), self.omega_model(t))
        beta_t, gamma_t, sigma_t, omega_t = kinetic
        S, E, I, R = z
        incidence    = (beta_t/self.N)  * S * I
        progression  =  sigma_t     * E
        waning_immun =  omega_t     * R
        recovery     =  gamma_t     * I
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

