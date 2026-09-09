"""
We have the following  parameterisations for kinetic parameters in compartment priors
    2. bounded trainable constant (bounds supplied by config)
    4. user chosen fixed constant from config (not trainable)


#------------------------------------------#
Example usage: SIR

beta_model:
    _target_: src.priors.kinetic_params.BoundedConstant
        lower: 0.05
        upper: 2.0

gamma_model:
    _target_: src.priors.kinetic_params.BoundedConstant
    lower: 0.05
    upper: 0.8

#------------------------------------------#
"""
from __future__ import annotations
from abc import abstractmethod
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx


class KineticParameter(eqx.Module):
    """
    Base class for time-dependent kinetic parameters.

    A kinetic parameter is  callable as `__call__ -> scalar`.
    Subclasses always take `key` as keyword-only constructor
    arguments, plus any parameterisation-specific kwargs (e.g. `lower`/`upper`
    for `BoundedConstant`), so any parameterisation can be hydra-instantiated
    interchangeably from config.
    """

    def __init__(self, *, key: jax.Array):
        del key



    @abstractmethod
    def __call__(self) -> Float[Array, ""]:
        ...


class BoundedConstant(KineticParameter):
    """
    Trainable scalar bounded to (lower, upper) via a sigmoid transform.

    #-------------------#
    Use this in a config as

    X_model:
        _target_: src.priors.kinetic_params.BoundedConstant
        lower: 0.05
        upper: 2.0

    #-------------------#
    """
    raw: Float[Array, ""]
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __init__(self,
                 *,
                 key: jax.Array,
                 lower: float,
                 upper: float,
                 ):
        super().__init__(key=key)
        self.raw = jax.random.normal(key)
        self.lower = float(lower)
        self.upper = float(upper)

    @property
    def value(self) -> Float[Array, ""]:
        """
        set min and max value and takes values within image of sigmoid
        within this interval
        """
        return self.lower + (self.upper - self.lower) * jax.nn.sigmoid(self.raw)

    def __call__(self) -> Float[Array, ""]:
        return jnp.asarray(self.value, dtype=jnp.float32)



class FixedConstant(KineticParameter):
    """
    Non-trainable scalar, fixed to `value` from config.

    #------------------------#
    Use this in a config as

    X_model:
        _target_: src.priors.kinetic_params.FixedConstant
        value: 0.3

    #-----------------------#
    """
    value: float = eqx.field(static=True)

    def __init__(self,
                 *,
                 key: jax.Array,
                 value: float,
                 ):
        super().__init__(key=key)
        self.value = float(value)

    def __call__(self) -> Float[Array, ""]:
        return jnp.asarray(self.value, dtype=jnp.float32)
