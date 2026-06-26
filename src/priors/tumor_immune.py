"""
Two-equation tumor-immune interaction prior.

Defines:
    - state space: (T, E)
    - T: tumor cell density
    - E: effector (immune) cell density
    - flows: tumor_growth, tumor_killing, immune_source, immune_stim, immune_death
    - state names: T, E
    - dim(latent) = 2

N is reused as the tumor carrying capacity K.

dT/dt = r(t)·T·(1 - T/N) - delta(t)·T·E
dE/dt = s(t) + rho(t)·T·E - mu(t)·E

All five kinetic rates are time-varying modules; use BoundedConstant in config
for a fixed-rate baseline or a NN module for a fully learned rate.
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


class PriorTumorImmune(CompartmentModelBase):
    """
    Two-equation tumor-immune prior (predator-prey type).

    dT/dt = r(t)·T·(1 - T/N) - delta(t)·T·E
    dE/dt = s(t)  + rho(t)·T·E  - mu(t)·E

    N is treated as the tumour carrying capacity.
    """
    r_model:     eqx.Module   # tumour proliferation rate
    delta_model: eqx.Module   # immune killing rate
    s_model:     eqx.Module   # immune source / constant recruitment
    rho_model:   eqx.Module   # tumour-stimulated immune proliferation
    mu_model:    eqx.Module   # immune cell death rate

    def __init__(self,
                 N: float,
                 t_scale: float,
                 key: jax.Array,
                 r_model:     eqx.Module | None = None,
                 delta_model: eqx.Module | None = None,
                 s_model:     eqx.Module | None = None,
                 rho_model:   eqx.Module | None = None,
                 mu_model:    eqx.Module | None = None,
                 ):
        super().__init__(N=N, t_scale=t_scale)
        r_key, delta_key, s_key, rho_key, mu_key = jax.random.split(key, 5)
        if any(m is None for m in (r_model, delta_model, s_model, rho_model, mu_model)):
            raise ValueError(
                "PriorTumorImmune requires r_model, delta_model, s_model, rho_model, mu_model"
                " in prior_cfg"
            )
        self.r_model     = self.instantiate_kinetic(r_model,     self.t_scale, r_key)
        self.delta_model = self.instantiate_kinetic(delta_model, self.t_scale, delta_key)
        self.s_model     = self.instantiate_kinetic(s_model,     self.t_scale, s_key)
        self.rho_model   = self.instantiate_kinetic(rho_model,   self.t_scale, rho_key)
        self.mu_model    = self.instantiate_kinetic(mu_model,    self.t_scale, mu_key)

    @property
    def kinetic_parameters(self) -> dict[str, Float[Array, ""]]:
        t0 = jnp.asarray(0.0, dtype=jnp.float32)
        return {
            "r":     self.r_model(t0),
            "delta": self.delta_model(t0),
            "s":     self.s_model(t0),
            "rho":   self.rho_model(t0),
            "mu":    self.mu_model(t0),
        }

    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "2"],
                   _args: Optional[Any] = None,
                   ) -> FlowTuple:
        """Returns untrained compartment flows."""
        T, E = z
        tumor_growth  = self.r_model(t)     * T * (1.0 - T / self.N)
        tumor_killing = self.delta_model(t) * T * E
        immune_source = self.s_model(t)
        immune_stim   = self.rho_model(t)   * T * E
        immune_death  = self.mu_model(t)    * E
        return tumor_growth, tumor_killing, immune_source, immune_stim, immune_death

    def rhs(self,
               _t: Float[Array, ""],
               _z: Float[Array, "2"],
               _args: Optional[Any],
               tumor_growth:  Float[Array, ""],
               tumor_killing: Float[Array, ""],
               immune_source: Float[Array, ""],
               immune_stim:   Float[Array, ""],
               immune_death:  Float[Array, ""],
               ) -> Float[Array, "2"]:
        """Constructs tumor-immune derivs from pre-computed flows."""
        dT = tumor_growth  - tumor_killing
        dE = immune_source + immune_stim   - immune_death
        return jnp.stack([dT, dE])

    @property
    def state_names(self) -> tuple[str, ...]:
        return ("T", "E")

    @property
    def state_dim(self) -> int:
        return len(self.state_names)
