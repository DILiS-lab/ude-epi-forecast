"""
We have the following  parameterisations for kinetic parameters in mechanical priors
    1. Generalized logistic (with trainable parameters)
    2. bounded trainable constant (bounds supplied by config)
    3. random trainable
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


this specifies the values/arrays for the kinetic parameters

#------------------------------------------#

"""


from __future__ import annotations
from abc import abstractmethod
from collections.abc import Callable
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

    sign: float = eqx.field(static=True)

    def __init__(self,
                 *,
                  t_scale: float,
                  key: jax.Array )-> None:
        decay = True
        if key is None:
            seed = 0
            key = jax.random.PRNGKey(seed)
        super().__init__(t_scale=t_scale, key=key)
        keys = jax.random.split(key, 6)

        self.x_K = jax.random.normal(keys[0])
        self.x_A = jax.random.normal(keys[1])
        self.x_M = jax.random.normal(keys[2])
        self.x_B = jax.random.normal(keys[3])
        self.x_Q = jax.random.normal(keys[4])
        self.x_v = jax.random.normal(keys[5])

        self.sign = 2 * decay - 1

    @property
    def K(self)-> Float[Array,""]:
        return jnn.softplus(self.x_K)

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
        # log-space to avoid float32 overflow (B*(t_scale-M) can exceed ~88 for
        # large train_end, causing exp→inf and NaN gradients in backprop)
        log_base = jnp.logaddexp(0.0, jnp.log(Q) + exponent)
        return K * jnp.exp(-log_base / v)




class AsymmetricGaussian(KineticParameter):
    """
    Asymmetric Gaussian bump for time-varying kinetic parameters.

    β(t) = A + (K  A) · exp(1/2 · ((t_scaled  M) / sigma(t))**2)

    where sigma(t) = sigma_L if t_scaled < M else sigma_R, allowing independent
    rise and fall speeds.  All parameters are bounded:
        A ∈ [lower, K]          — endemic floor
        K ∈ [lower, upper]      — peak value
        M ∈ [0, 1]              — peak time (normalised)
        sigma_L, sigma_R ∈ [min_sigma, max_sigma]  — rise / fall width

    #-------------------#
    In config use as:

    beta_model:
        _target_: src.priors.kinetic_params.AsymmetricGaussian
        lower: 0.05
        upper: 1.5

    #-------------------#
    """
    x_K:     Float[Array, ""]
    x_A:     Float[Array, ""]
    x_M:     Float[Array, ""]
    x_sigma_L: Float[Array, ""]
    x_sigma_R: Float[Array, ""]

    lower:     float = eqx.field(static=True)
    upper:     float = eqx.field(static=True)
    min_sigma: float = eqx.field(static=True)
    max_sigma: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        t_scale: float,
        key: jax.Array,
        lower: float = 0.05,
        upper: float = 1.5,
        min_sigma: float = 0.05,
        max_sigma: float = 1.0,
        init_scale: float = 0.3,
    ) -> None:
        super().__init__(t_scale=t_scale, key=key)
        keys = jax.random.split(key, 5)
        self.x_K       = init_scale * jax.random.normal(keys[0])
        self.x_A       = init_scale * jax.random.normal(keys[1])
        self.x_M       = init_scale * jax.random.normal(keys[2])
        self.x_sigma_L = init_scale * jax.random.normal(keys[3])
        self.x_sigma_R = init_scale * jax.random.normal(keys[4])
        self.lower     = float(lower)
        self.upper     = float(upper)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)

    @property
    def K(self) -> Float[Array, ""]:
        return self.lower + (self.upper - self.lower) * jnn.sigmoid(self.x_K)

    @property
    def A(self) -> Float[Array, ""]:
        return self.lower + (self.K - self.lower) * jnn.sigmoid(self.x_A)

    @property
    def M(self) -> Float[Array, ""]:
        return jnn.sigmoid(self.x_M)

    @property
    def sigma_L(self) -> Float[Array, ""]:
        return self.min_sigma + (self.max_sigma - self.min_sigma) * jnn.sigmoid(self.x_sigma_L)

    @property
    def sigma_R(self) -> Float[Array, ""]:
        return self.min_sigma + (self.max_sigma - self.min_sigma) * jnn.sigmoid(self.x_sigma_R)

    def __call__(self, t: Float[Array, ""]) -> Float[Array, ""]:
        t_scaled = t * self.t_scale
        sigma = jnp.where(t_scaled < self.M, self.sigma_L, self.sigma_R)
        exponent = -0.5 * ((t_scaled - self.M) / sigma) ** 2
        return self.A + (self.K - self.A) * jnp.exp(exponent)


class DoubleLogistic(KineticParameter):
    """
    Double logistic for time-varying kinetic parameters.

    β(t) = A + (K - A) ·sigma(B_L·(t_scaled-  M_L)) · (1 - sigma(B_R·(t_scaled -  M_R)))

    Independent rise (left sigmoid) and fall (right sigmoid), giving a
    flexible unimodal bump that can have flat tops, sharp onsets, and
    slow declines — or any asymmetric wave shape.  All parameters bounded.

        A  ∈ [lower, K]     — endemic floor
        K  ∈ [lower, upper] — plateau / peak
        M_L ∈ [0, 1]        — onset time (normalised)
        M_R ∈ [0, 1]        — decline time (normalised), constrained ≥ M_L
        B_L, B_R > 0        — rise / fall steepness

    #-------------------#
    In config use as:

    beta_model:
        _target_: src.priors.kinetic_params.DoubleLogistic
        lower: 0.05
        upper: 1.5

    #-------------------#
    """
    x_K:   Float[Array, ""]
    x_A:   Float[Array, ""]
    x_ML:  Float[Array, ""]
    x_gap: Float[Array, ""]  # softplus → M_R = M_L + gap (ensures M_R ≥ M_L)
    x_BL:  Float[Array, ""]
    x_BR:  Float[Array, ""]

    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        t_scale: float,
        key: jax.Array,
        lower: float = 0.05,
        upper: float = 1.5,
        init_scale: float = 0.3,
    ) -> None:
        super().__init__(t_scale=t_scale, key=key)
        keys = jax.random.split(key, 6)
        self.x_K   = init_scale * jax.random.normal(keys[0])
        self.x_A   = init_scale * jax.random.normal(keys[1])
        self.x_ML  = init_scale * jax.random.normal(keys[2])
        self.x_gap = init_scale * jax.random.normal(keys[3])
        self.x_BL  = init_scale * jax.random.normal(keys[4])
        self.x_BR  = init_scale * jax.random.normal(keys[5])
        self.lower = float(lower)
        self.upper = float(upper)

    @property
    def K(self) -> Float[Array, ""]:
        return self.lower + (self.upper - self.lower) * jnn.sigmoid(self.x_K)

    @property
    def A(self) -> Float[Array, ""]:
        return self.lower + (self.K - self.lower) * jnn.sigmoid(self.x_A)

    @property
    def M_L(self) -> Float[Array, ""]:
        return jnn.sigmoid(self.x_ML)

    @property
    def M_R(self) -> Float[Array, ""]:
        return self.M_L + jnn.softplus(self.x_gap)

    @property
    def B_L(self) -> Float[Array, ""]:
        return jnn.softplus(self.x_BL) * 10.0  # scale: moderate steepness at init

    @property
    def B_R(self) -> Float[Array, ""]:
        return jnn.softplus(self.x_BR) * 10.0

    def __call__(self, t: Float[Array, ""]) -> Float[Array, ""]:
        t_scaled = t * self.t_scale
        rise = jnn.sigmoid(self.B_L * (t_scaled - self.M_L))
        fall = 1.0 - jnn.sigmoid(self.B_R * (t_scaled - self.M_R))
        return self.A + (self.K - self.A) * rise * fall


class MLPKinetic(KineticParameter):
    """
    Time-dependent kinetic parameter via a small MLP: t -> scalar,
    bounded to (lower, upper) via a sigmoid output transform.

    #-------------------#
    In config use this as:

    X_model:
        _target_: src.priors.kinetic_params.MLPKinetic
        lower: 0.05
        upper: 2.0
        width_size: 16
        depth: 2

    #-------------------#
    """
    mlp: eqx.nn.MLP
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __init__(self,
                 *,
                 t_scale: float,
                 key: jax.Array,
                 lower: float,
                 upper: float,
                 width_size: int = 16,
                 depth: int = 2,
                 activation: Callable = jax.nn.tanh,
                 ):
        super().__init__(t_scale=t_scale, key=key)
        self.mlp = eqx.nn.MLP(
            in_size=1,
            out_size=1,
            width_size=width_size,
            depth=depth,
            activation=activation,
            key=key,
        )
        self.lower = float(lower)
        self.upper = float(upper)

    def __call__(self, t: Float[Array, ""]) -> Float[Array, ""]:
        t_scaled = jnp.atleast_1d(t)
        raw = jnp.squeeze(self.mlp(t_scaled))
        return self.lower + (self.upper - self.lower) * jax.nn.sigmoid(raw)





class BoundedConstant(KineticParameter):
    """
    Trainable scalar bounded to (lower, upper) via a sigmoid transform.

    Replaces the per-prior `*_raw` + sigmoid-affine property pattern

    with a config-driven,
    swappable kinetic parameter.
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




class BoundedBelowConstant(KineticParameter):
    """
    Trainable positive scalar via softplus (unbounded above).

    #-------------------#
    Use this in a config


    X_model:
        _target_: src.priors.kinetic_params.BoundedBelowConstant
        value: 0.3
    #-------------------#
    """
    value: Float[Array, ""]

    def __init__(self,
                 *,
                 t_scale: float,
                 key: jax.Array,
                 ):
        super().__init__(t_scale=t_scale, key=key)
        self.value = jax.random.normal(key)

    def __call__(self, _t: Float[Array,""]) -> Float[Array,""]:
        parameter = jax.nn.softplus(self.value)
        return parameter




class LockdownBeta(KineticParameter):
    """
    Lockdown 2-piecewise beta
    constant before lockdown -> exponential decay

    beta(t) = beta0                                       t < lockdown_index
    beta(t) = beta0 * exp(-(t - t_l) / tau) + beta1      t >= lockdown_index

    Matches Farooq & Bazaz (2020), Chaos Solitons Fractals 138:110148, Eq. 13.

    Note: the switch at t_l is discontinuous

    lockdown_index determines switch time

    #-------------------#
    Config usage:

    beta_model:
        _target_: src.priors.kinetic_params.LockdownBeta
        lockdown_index: 50
        lower: 0.05
        upper: 2.0
    #-------------------#
    """
    beta0_raw:      Float[Array, ""]
    beta1_raw:      Float[Array, ""]
    tau_raw:        Float[Array, ""]
    lower:          float = eqx.field(static=True)
    upper:          float = eqx.field(static=True)
    lockdown_index: float = eqx.field(static=True)

    def __init__(self,
                 *,
                 t_scale: float,
                 key: jax.Array,
                 lockdown_index: float,
                 lower: float = 0.05,
                 upper: float = 2.0,
                 ):
        super().__init__(t_scale=t_scale, key=key)
        k0, k1, kt = jax.random.split(key, 3)
        self.beta0_raw      = jax.random.normal(k0)
        self.beta1_raw      = jax.random.normal(k1)
        self.tau_raw        = jax.random.normal(kt)
        self.lower          = float(lower)
        self.upper          = float(upper)
        self.lockdown_index = float(lockdown_index)

    @property
    def beta0(self) -> Float[Array, ""]:
        beta0 = self.lower + (self.upper - self.lower) * jax.nn.sigmoid(self.beta0_raw)
        return beta0

    @property
    def beta1(self) -> Float[Array, ""]:
        beta1 = self.lower + (self.upper - self.lower) * jax.nn.sigmoid(self.beta1_raw)
        return beta1

    @property
    def tau(self) -> Float[Array, ""]:
        tau = jax.nn.softplus(self.tau_raw)
        return tau

    def __call__(self, t: Float[Array, ""]) -> Float[Array, ""]:
        t_l = jnp.asarray(self.lockdown_index, dtype=jnp.float32)
        beta_lockdown = self.beta0 * jnp.exp(-(t - t_l) / self.tau) + self.beta1
        return jnp.where(t >= t_l, beta_lockdown, self.beta0) # disc
