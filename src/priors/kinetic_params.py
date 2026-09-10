"""
We have the following  parameterisations for kinetic parameters in compartment priors
    1. Generalized logistic (with trainable parameters)
    2. bounded trainable constant (bounds supplied by config)
    4. user chosen fixed constant from config (not trainable)





#------------------------------------------#
Example usage :
for SEIR one possible setup would be

beta_model:
    _target_: src.priors.kinetic_params.GeneralizedLogistic

gamma_model:
    _target_: src.priors.kinetic_params.BoundedConstant
    lower: 0.05
    upper: 0.8

sigma_model:
    _target_: src.priors.kinetic_params.BoundedConstant
    lower: 0.02
    upper: 1.0
#------------------------------------------#
"""
from __future__ import annotations
from abc import abstractmethod
import jax
import jax.numpy as jnp
import jax.nn as jnn
from jaxtyping import Float, Array
import equinox as eqx


class KineticParameter(eqx.Module):
    """
    Base class for time-dependent kinetic parameters.

    A kinetic parameter is anything callable as `__call__(t) -> scalar`.
    Subclasses always take `t_scale` and `key` as keyword-only constructor
    arguments, plus any parameterisation-specific kwargs (e.g. `lower`/`upper`
    for `BoundedConstant`), so any parameterisation can be hydra-instantiated
    interchangeably from config.
    """
    t_scale: float = eqx.field(static=True)

    def __init__(self, *, t_scale: float, key: jax.Array):
        del key
        self.t_scale = float(t_scale)


    @abstractmethod
    def __call__(self, _t: Float[Array, ""]) -> Float[Array, ""]:
        ...





class GeneralizedLogistic(KineticParameter):
    """
    Generalized logistic
    https://en.wikipedia.org/wiki/Generalised_logistic_function


    #-------------------#
    USE as

    X_model:
        _target_: src.priors.kinetic_params.GeneralizedLogistic

    #-------------------#
    """
    x_K: Float[Array, ""]
    x_A: Float[Array, ""]
    x_M: Float[Array, ""]
    x_B: Float[Array, ""]
    x_Q: Float[Array, ""]
    x_v: Float[Array, ""]

    sign: float  = eqx.field(static=True)
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __init__(self,
                 *,
                  t_scale: float,
                  key: jax.Array,
                  lower: float = 0.05,
                  upper: float = 2.0,
                  )-> None:
        decay = True
        super().__init__(t_scale=t_scale, key=key)
        keys = jax.random.split(key, 6)

        self.x_K = jax.random.normal(keys[0])
        self.x_A = jax.random.normal(keys[1])
        self.x_M = jax.random.normal(keys[2])
        self.x_B = jax.random.normal(keys[3])
        self.x_Q = jax.random.normal(keys[4])
        self.x_v = jax.random.normal(keys[5])

        self.sign  = 2 * decay - 1
        self.lower = float(lower)
        self.upper = float(upper)

    @property
    def K(self)-> Float[Array,""]:
        # bounded via sigmoid, same pattern as BoundedConstant below --
        # softplus alone (the old implementation) has no
        # upper bound, and nothing in the loss stops K drifting arbitrarily large
        # during training (observed: beta scaled 1.09->6.5, R0 1.79->8.24 over
        # 3000 epochs on one run, with the forecast diverging to match)
        return self.lower + (self.upper - self.lower) * jnn.sigmoid(self.x_K)

    @property
    def A(self)-> Float[Array,""]:
        return jnn.sigmoid(self.x_A) * self.K

    @property
    def M(self)-> Float[Array,""]:
        return jnn.sigmoid(self.x_M)

    @property
    def B(self)-> Float[Array,""]:
        return jnn.softplus(self.x_B)

    @property
    def Q(self)-> Float[Array,""]:
        return jnn.softplus(self.x_Q)

    @property
    def v(self)-> Float[Array,""]:
        return jnn.softplus(self.x_v)

    #@eqx.filter_jit()
    def __call__(self, t: Float[Array, ""])-> Float[Array,""]:
        K, A, M, B, Q, v = self.K, self.A, self.M, self.B, self.Q, self.v
        sign = self.sign
        t_scaled = t * self.t_scale
        exponent = sign * B * (t_scaled - M)
        # log-space to avoid float32 overflow (B*(t_scale-M) for
        # large train_end, causing exp→inf and NaN gradients in backprop)
        log_base = jnp.logaddexp(0.0, jnp.log(Q) + exponent)
        return K * jnp.exp(-log_base / v)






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
                 t_scale: float,
                 key: jax.Array,
                 lower: float,
                 upper: float,
                 ):
        super().__init__(t_scale=t_scale, key=key)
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

    def __call__(self, _t: Float[Array, ""]) -> Float[Array, ""]:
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
                 t_scale: float,
                 key: jax.Array,
                 value: float,
                 ):
        super().__init__(t_scale=t_scale, key=key)
        self.value = float(value)

    def __call__(self, _t: Float[Array, ""]) -> Float[Array, ""]:
        return jnp.asarray(self.value, dtype=jnp.float32)
