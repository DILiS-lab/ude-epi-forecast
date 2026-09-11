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
    beta:  eqx.Module
    gamma: eqx.Module
    sigma: eqx.Module
    omega: eqx.Module

    def __init__(self,
                 N: float,
                 key: jax.Array,
                 beta:  eqx.Module | None = None,
                 gamma: eqx.Module | None = None,
                 sigma: eqx.Module | None = None,
                 omega: eqx.Module | None = None,
                 ):
        super().__init__(N=N)
        beta_key, gamma_key, sigma_key, omega_key = jax.random.split(key, 4)

        self.require_kinetic_models(
            "PriorSeirs", beta=beta, gamma=gamma,
            sigma=sigma, omega=omega)

        self.beta  = self.instantiate_kinetic(beta,  beta_key)
        self.gamma = self.instantiate_kinetic(gamma, gamma_key)
        self.sigma = self.instantiate_kinetic(sigma, sigma_key)
        self.omega = self.instantiate_kinetic(omega, omega_key)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        return {
        "beta":  self.beta(),
        "gamma": self.gamma(),
        "sigma": self.sigma(),
        "omega": self.omega(),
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
            kinetic = (self.beta(), self.gamma(),
                       self.sigma(), self.omega())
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

