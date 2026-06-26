"""
SIRVD mechanical prior.

Defines:
    - state space: (S, I, R, V, D)
    - flows: incidence, recovery, death, vaccination, waning
    - RHS construction via flows
    - state names: S, I, R, V, D
    - dim(latent) = 5

Susceptibles are vaccinated at rate alpha (V is a fully-protected absorbing state).
Recovered individuals re-enter S at rate sigma (waning immunity).
beta and alpha are time-varying kinetic models; gamma, delta, sigma are scalar parameters.

dS/dt = -beta(t)·SI/N + sigma·R  - alpha(t)·S
dI/dt =  beta(t)·SI/N - gamma·I  - delta·I
dR/dt =  gamma·I      - sigma·R
dV/dt =  alpha(t)·S
dD/dt =  delta·I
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

FlowTuple = tuple[Float[Array, ""], ...]


class PriorSirvd(CompartmentModelBase):
    """
    SIRVD prior.

    beta and alpha are time-varying kinetic modules.
    gamma, delta, sigma are learnable scalar parameters.
    """
    beta_model:  eqx.Module
    alpha_model: eqx.Module
    gamma_raw:   Float[Array, ""]
    delta_raw:   Float[Array, ""]
    sigma_raw:   Float[Array, ""]

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 beta_model:  eqx.Module | None = None,
                 alpha_model: eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        gamma_key, delta_key, sigma_key, beta_key, alpha_key = jax.random.split(key, 5)
        self.gamma_raw = jax.random.normal(gamma_key)
        self.delta_raw = jax.random.normal(delta_key) - 3.0   # delta << gamma at init
        self.sigma_raw = jax.random.normal(sigma_key) - 4.0   # waning starts near zero
        if beta_model is None:
            raise ValueError("PriorSirvd requires beta_model in prior_cfg")
        if alpha_model is None:
            raise ValueError("PriorSirvd requires alpha_model in prior_cfg")
        self.beta_model  = self.instantiate_kinetic(beta_model,  self.t_scale, beta_key)
        self.alpha_model = self.instantiate_kinetic(alpha_model, self.t_scale, alpha_key)

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "beta":  self.beta_model(t0),
            "alpha": self.alpha_model(t0),
            "gamma": self.gamma,
            "delta": self.delta,
            "sigma": self.sigma,
        }

    @property
    def gamma(self) -> Float[Array, ""]:
        """Recovery rate in (0.05, 0.80) — consistent with SIR/SIRD bounds."""
        return 0.05 + 0.75 * jax.nn.sigmoid(self.gamma_raw)

    @property
    def delta(self) -> Float[Array, ""]:
        """Death rate; softplus with init shift so delta << gamma at start."""
        return jax.nn.softplus(self.delta_raw)

    @property
    def sigma(self) -> Float[Array, ""]:
        """Waning / reinfection rate; near-zero at init."""
        return jax.nn.softplus(self.sigma_raw)

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "5"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        """Returns untrained compartment flows."""
        S, I, R, _, _ = z
        incidence   = self.beta_model(t)  / self.N * S * I
        recovery    = self.gamma          * I
        death       = self.delta          * I
        vaccination = self.alpha_model(t) * S
        waning      = self.sigma          * R
        return incidence, recovery, death, vaccination, waning

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "5"],
               _args: Optional[Any],
               incidence:   Float[Array, ""],
               recovery:    Float[Array, ""],
               death:       Float[Array, ""],
               vaccination: Float[Array, ""],
               waning:      Float[Array, ""],
               ) -> Float[Array, "5"]:
        """Constructs SIRVD derivs from pre-computed flows."""
        dS = -incidence - vaccination + waning
        dI =  incidence - recovery    - death
        dR =  recovery  - waning
        dV =  vaccination
        dD =  death
        return jnp.stack([dS, dI, dR, dV, dD])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("S", "I", "R", "V", "D")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
