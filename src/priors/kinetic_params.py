"""
We have the following  parameterisations for kinetic parameters in compartment priors
    2. bounded trainable constant (bounds supplied by config)
    4. user chosen fixed constant from config (not trainable)


A kinetic parameter is  callable as `__call__ -> scalar`.
Trainable scalar bounded to (lower, upper) via a sigmoid transform.
"""
from __future__ import annotations
from typing import Optional
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx


class KineticParameter(eqx.Module):
    """
    A single scalar kinetic parameter, fixed or trainable within bounds.

    Fixed:
        X_model:
            _target_: src.priors.kinetic_params.KineticParameter
            value: 0.34
            lower: 0.05
            upper: 2.0
            trainable: false

    Trainable, starting at `value`:
        X_model:
            _target_: src.priors.kinetic_params.KineticParameter
            value: 1.4
            lower: 0.05
            upper: 2.0
            trainable: true

    Trainable, starting from a random draw over [lower, upper] (e.g. for an
    ensemble of runs with different seeds):
        X_model:
            _target_: src.priors.kinetic_params.KineticParameter
            value: 1.4
            lower: 0.05
            upper: 2.0
            trainable: true
            random_init: true
    """
    # this is for trainable values for the kinetic parameters
    raw: Optional[Float[Array, ""]]

    # this is for user specificed values but also for fixed initialisation
    fixed_value: float = eqx.field(static=True)

    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    trainable: bool = eqx.field(static=True)

    def __init__(self,
                 *,
                 key: jax.Array,
                 value: float,
                 lower: float,
                 upper: float,
                 trainable: bool = False,
                 random_init: bool = False,
                 ):
        if trainable and lower >= upper:
            raise ValueError(
                f"trainable=True needs lower < upper, got lower={lower}, upper={upper}"
            )

        self.fixed_value = float(value)
        self.lower = float(lower)
        self.upper = float(upper)
        self.trainable = bool(trainable)

        if not trainable:
            self.raw = None
            return

        if random_init:
            u = jax.random.uniform(key)
        else:
            u = (self.fixed_value - self.lower) / (self.upper - self.lower)
        self.raw = jax.scipy.special.logit(jnp.asarray(u, dtype=jnp.float32))

    @property
    def value(self) -> Float[Array, ""]:
        if not self.trainable:
            return jnp.asarray(self.fixed_value, dtype=jnp.float32)
        return self.lower + (self.upper - self.lower) * jax.nn.sigmoid(self.raw)

    def __call__(self) -> Float[Array, ""]:
        return jnp.asarray(self.value, dtype=jnp.float32)
