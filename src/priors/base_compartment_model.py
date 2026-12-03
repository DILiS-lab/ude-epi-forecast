"""
Base class for mechanicistic priors also known as compartment models

https://en.wikipedia.org/wiki/Compartmental_models_(epidemiology)

Models disease dynamics by breaking the population up into discrete compartments

Priors must be in the form
- derivs
- base_flows
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
from typing import Optional, Any
from abc import abstractmethod
import jax
from jaxtyping import Float, Array
import equinox as eqx
import hydra
from omegaconf import DictConfig

FlowTuple = tuple[Float[Array, ""], ...]

class CompartmentModelBase(eqx.Module):
    """
    Base class for compartment model priors.
    """
    N: float = eqx.field(static=True)

    @staticmethod
    def instantiate_kinetic(cfg_or_module: "eqx.Module | DictConfig",
                             key: jax.Array) -> eqx.Module:
        """
        Hydra-instantiate a kinetic parameter from its config
        """
        if isinstance(cfg_or_module, DictConfig):
            return hydra.utils.instantiate(cfg_or_module, key=key)
        return cfg_or_module

    @staticmethod
    def require_kinetic_models(prior_name: str, **models: "eqx.Module | DictConfig | None") -> None:
        """
        Raise if any of the given kinetic-parameter models are missing (None),
        naming only the ones that are actually absent.
        """
        missing = [name for name, value in models.items() if value is None]
        if missing:
            raise ValueError(f"{prior_name} requires {', '.join(missing)} in prior_cfg")

    def __init__(self, N: float):
        self.N = float(N)

    @property
    @abstractmethod
    def kinetic_parameters(self) -> dict[str,Float[Array,""]]:
        """
        kinetic parameters of the prior.
        Example:
            SIR:  {"beta": ..., "gamma": ...}
        """
        raise NotImplementedError

    @property
    def kinetic_parameter_names(self) -> tuple[str, ...]:
        """
        useful for logging and reporting
        """
        return tuple(self.kinetic_parameters.keys())


    @abstractmethod
    def base_flows( self,
                    t: Float[Array, ""],
                    z: Float[Array, "D"],
                    args: Optional[Any]=None,
                    kinetic :Optional[tuple] = None,
                   ) -> FlowTuple:
        """
        Each mechnical prior must have processes defined between compartments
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
        NOTE: the unpacking of *flows is done explicitly in the subclasses
        """
        raise NotImplementedError("Subclass must implement rhs()")


    @property
    def state_dim(self) -> int:
        """
        useful for more automated construction
        since we need out_size = dim(state_space)
        """
        return len(self.state_names)

    @property
    @abstractmethod
    def state_names(self)-> tuple[str, ...]:
        """
        Each compartment model must declare state names
        this is for the lookup with the initial integration conditions
        and for plotting and logging
        NOTE: the order must match the z[i]

        Returns
            state_names - a tuple of names ("S", "E", "I", "R")

        """
        raise NotImplementedError


    def derivs(self,
               t: Float[Array, ""],
               z: Float[Array, "D"],
               args: Optional[Any]=None,
               kinetic :Optional[tuple] = None,
               )->Float[Array, "D"]:
        """
        Integration-facing method.
        Assembles processes between compartments (flows) then constructs dz/dt.
        Returns:
            dz - dz/dt, one entry per compartment, in state_names order

        Args:
            t       - time (scaled if chosen to be)
            z       - current state, in state_names order
            args    - passed through to base_flows and rhs; no current prior uses it
            kinetic - optional tuple of all kinetic parameter values, in the prior's own order
                      (as kinetic_parameters), replacing the prior's own; None uses the
                      prior's. Passed to base_flows. No caller passes it here today: the
                      UDE's parameter correction calls base_flows directly.
        """
        processes = self.base_flows(t, z, args, kinetic)
        dz = self.rhs(t, z, args, *processes)
        return dz
