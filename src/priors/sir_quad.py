"""
SIR compartment prior with an extra quadratic infection term (ground-truth generator).

Defines:
    - state space: (S, I, R)
    - flows: incidence, recovery, quad_incidence
    - RHS(derivs) construction via flows
    - state names : S,I,R
    - dim(latent) = 3

The S -> I process carries an additional I-dependent term sigma/N * S * I^2 on top of
the usual bilinear incidence beta/N * S * I:

    dS/dt = - beta/N S I - sigma/N S I^2
    dI/dt =   beta/N S I + sigma/N S I^2 - gamma I
    dR/dt =   gamma I

By construction dS + dI + dR = 0, so N is conserved. This prior is intended only for
generating synthetic data (see scripts/gen_synth_from_prior.py); the UDE models train on
the plain SIR prior (src/priors/sir.py) and must *learn* the extra term.

Compartments:
    S : susceptible
    I : infected
    R : removed
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
from typing import Optional, Any
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
from src.priors.base_compartment_model import CompartmentModelBase


class PriorSirQuad(CompartmentModelBase):
    """
    SIR prior with an extra quadratic (sigma/N * S * I^2) infection term.

    Kinetic parameter parameterisation is determined by
    config that calls function in src/priors/kinetic_params.py
    """
    beta_model:  eqx.Module
    gamma_model: eqx.Module
    sigma_model: eqx.Module

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model:  eqx.Module | None = None,
                 gamma_model: eqx.Module | None = None,
                 sigma_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        sigma_key, gamma_key, beta_key = jax.random.split(key, 3)

        self.require_kinetic_models(
            "PriorSirQuad", beta_model=beta_model, gamma_model=gamma_model, sigma_model=sigma_model)

        self.beta_model  = self.instantiate_kinetic(beta_model,  self.t_scale, beta_key)
        self.gamma_model = self.instantiate_kinetic(gamma_model, self.t_scale, gamma_key)
        self.sigma_model = self.instantiate_kinetic(sigma_model, self.t_scale, sigma_key)


    @property
    def kinetic_parameters(self)-> dict[str, Float[Array, ""]]:
        """
        kinetic dict
        """
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "gamma": self.gamma_model(t0),
            "sigma": self.sigma_model(t0),
        }


    def base_flows(self,
                t: Float[Array, ""],
                z: Float[Array, "3"],
                _args: Optional[Any]=None,
                kinetic: Optional[tuple] = None,
                ) -> tuple[Float[Array, ""], ...]:
        """
        outputs untrained compartment flows
        """
        if kinetic is None:
            kinetic = (self.beta_model(t), self.gamma_model(t), self.sigma_model(t))
        beta_t, gamma_t, sigma_t = kinetic
        S, I, _ = z
        incidence      = (beta_t/self.N)  * S * I
        recovery       =  gamma_t * I
        quad_incidence = (sigma_t/self.N) * S * I * I
        return incidence, recovery, quad_incidence


    def rhs( self,
                _t: Float[Array, ""],
                _z: Float[Array, "3"],
                _args: Optional[Any],
                incidence      : Float[Array, ""],
                recovery       : Float[Array, ""],
                quad_incidence : Float[Array, ""],
                ) -> Float[Array, "3"]:
        """
        constructs SIR-with-quadratic derivs using preconstructed flows
        """
        dS = - incidence - quad_incidence
        dI =   incidence + quad_incidence - recovery
        dR =   recovery
        return jnp.stack([dS, dI, dR])


    @property
    def state_names(self) -> tuple[str, ...]:
        """
        useful for plotting and logging
        """
        return ("S","I","R")
