"""
Base class for mechanicistic priors also known as compartment models e.g. SEIR

https://en.wikipedia.org/wiki/Compartmental_models_(epidemiology)

Priors must be in the form
- derivs
- base_flows
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
# pylint: disable=arguments-differ
from typing import Optional, Any
from abc import abstractmethod
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
import hydra
from omegaconf import DictConfig

FlowTuple = tuple[Float[Array, ""], ...]


class CompartmentModelBase(eqx.Module):
    """
    Base class for compartment model priors (e.g. SIR, SEIR, Lotka-Volterra).
    """
    N: float = eqx.field(static=True)
    t_scale: float = eqx.field(static=True)

    @staticmethod
    def inverse_softplus(x: float):
        return jnp.log(jnp.expm1(x))

    @staticmethod
    def inverse_unit_interval(x: float):
        return jnp.log(x / (1.0 - x))

    @staticmethod
    def unit_interval(x):
        return jax.nn.sigmoid(x)

    @staticmethod
    def instantiate_kinetic(cfg_or_module: "eqx.Module | DictConfig",
                             t_scale: float,
                             key: jax.Array) -> eqx.Module:
        """
        Hydra-instantiate a kinetic parameter (e.g. BoundedConstant,
        GeneralizedLogistic) from its config, or pass through an
        already-constructed eqx.Module unchanged.
        """
        if isinstance(cfg_or_module, DictConfig):
            return hydra.utils.instantiate(cfg_or_module, t_scale=t_scale, key=key)
        return cfg_or_module

    def __init__(self, N: float, t_scale: float):
        self.t_scale = float(t_scale)
        self.N = float(N)

    @property
    @abstractmethod
    def kinetic_parameters(self) -> dict[str,Float[Array,""]]:
        """
        kinetic parameters of the prior.
        Example:
            SIR  -> {"beta": ..., "gamma": ...}
        """
        raise NotImplementedError

    @property
    def kinetic_parameter_names(self) -> tuple[str, ...]:
        """
        useful for logging and reporting
        """
        return tuple(self.kinetic_parameters.keys())


    @abstractmethod
    def base_flows(self,
                   t: Float[Array, ""],
                   z: Float[Array, "D"],
                   args: Optional[Any]=None,
                   ) -> FlowTuple:
        """
        Each mechnical prior must have flows defined between compartments
        """
        raise NotImplementedError("Subclass must implement base_flows()")

    @abstractmethod
    def rhs(self,
            t: Float[Array,""],
            z: Float[Array, "D"],
            args: Optional[Any],
            *flows: FlowTuple,
            ) -> Float[Array, "D"]:# pylint: disable=arguments-differ
        """
        Each mechanical prior's ode system should use the flows method

        NOTE: the unpacking of *flows is done explicitly in the subclasses
        """
        raise NotImplementedError("Subclass must implement rhs()")

    @property
    def state_names(self) -> tuple[str, ...]:
        """
        generic fall back for names
        """
        return tuple(f"z{i}" for i in range(self.state_dim))

    @property
    def state_dim(self) -> int:
        """
        useful for more automated construction
        since we need out_size = dim(state_space)
        """
        raise NotImplementedError("must supply state dim")


    def derivs(self,
               t: Float[Array, ""],
               z: Float[Array, "D"],
               args: Optional[Any]=None,
               )->Float[Array, "D"]:
        """
        Integration-facing method. Assembles flows then constructs dz/dt.
        """
        flows = self.base_flows(t, z, args)
        dz = self.rhs(t, z, args, *flows)
        return dz
