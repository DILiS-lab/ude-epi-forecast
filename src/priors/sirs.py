"""
SIRS mechanical prior.

Defines:
    - state space: (S, I, R)
    - flows: incidence, recovery
    - RHS construction via flows

Compartments:
    S : susceptible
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


class PriorSirs(CompartmentModelBase):
    """
    General Sirs prior
    # omega ; waning immunity rate (R - S )

    Kinetic parameter parameterisation is determined by
    choices in config that calls function in
    src/priors/kinetic_params.py
    """
    beta:  eqx.Module
    gamma: eqx.Module
    omega: eqx.Module

    def __init__(self,
                 N: float,
                 key: jax.Array,
                 beta:  eqx.Module | None = None,
                 gamma: eqx.Module | None = None,
                 omega: eqx.Module | None = None,
                 ):
        super().__init__(N=N)
        beta_key, gamma_key, omega_key = jax.random.split(key, 3)

        self.require_kinetic_models(
            "PriorSirs", beta=beta, gamma=gamma, omega=omega)

        self.beta  = self.instantiate_kinetic(beta,  beta_key)
        self.gamma = self.instantiate_kinetic(gamma, gamma_key)
        self.omega = self.instantiate_kinetic(omega, omega_key)

    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        Kinetic para dict to allow generic UDE constructors
        """
        return {
        "beta":  self.beta(),
        "gamma": self.gamma(),
        "omega": self.omega(),
    }


    def base_flows( self,
                    t : Float[Array, ""],
                    z : Float[Array, "3"],
                    _args:Optional[Any]= None,
                    kinetic: Optional[tuple] = None,
                    ) -> tuple[Float[Array, ""], ...]:
        """
        outputs untrained Sirs compartment flows
        """
        if kinetic is None:
            kinetic = (self.beta(), self.gamma(), self.omega())
        beta_t, gamma_t, omega_t = kinetic
        S, I, R = z
        incidence       = (beta_t/self.N)  * S * I
        recovery        =  gamma_t     * I
        waning_immunity =  omega_t     * R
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
