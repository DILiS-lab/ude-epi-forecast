"""
Unit tests for src/priors/kinetic_params.py

Classes are instantiated directly
Each kinetic parameter class is tested for:
shape,dtype,finiteness, gradient flow.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest

from src.priors.kinetic_params import (
    AsymmetricGaussian,
    BoundedBelowConstant,
    BoundedConstant,
    DoubleLogistic,
    FixedConstant,
    GeneralizedLogistic,
)

key = jax.random.PRNGKey(0) # seed = 0
time_values = [jnp.array(0.0), jnp.array(0.5), jnp.array(1.0)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_fixed():
    return FixedConstant(value=0.3, t_scale=1.0, key=key)

def make_bounded():
    return BoundedConstant(lower=0.05, upper=0.8, t_scale=1.0, key=key)

def make_bounded_below():
    return BoundedBelowConstant(t_scale=1.0, key=key)

def make_gen_logistic():
    return GeneralizedLogistic(t_scale=1.0, key=key)

def make_asym_gaussian():
    return AsymmetricGaussian(lower=0.05, upper=1.5, min_sigma=0.05, max_sigma=1.0, t_scale=1.0, key=key)

def make_double_logistic():
    return DoubleLogistic(lower=0.05, upper=1.5, t_scale=1.0, key=key)

def _has_nonzero_grad(model):
    grad = eqx.filter_grad(lambda m: m(jnp.array(0.5)))(model)
    arrays = jax.tree_util.tree_leaves(eqx.filter(grad, eqx.is_array))
    return len(arrays) > 0 and any(bool(jnp.any(g != 0)) for g in arrays)


ALL_CLASSES = [
    ("FixedConstant",        make_fixed),
    ("BoundedConstant",      make_bounded),
    ("BoundedBelowConstant", make_bounded_below),
    ("GeneralizedLogistic",  make_gen_logistic),
    ("AsymmetricGaussian",   make_asym_gaussian),
    ("DoubleLogistic",       make_double_logistic),
]

TRAINABLE_CLASSES = [
    ("BoundedConstant",      make_bounded),
    ("BoundedBelowConstant", make_bounded_below),
    ("GeneralizedLogistic",  make_gen_logistic),
    ("AsymmetricGaussian",   make_asym_gaussian),
    ("DoubleLogistic",       make_double_logistic),
]


# ---------------------------------------------------------------------------
# Common: shape, dtype, finiteness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_scalar(name, make):
    # __call__ must return a 0-d array, not a vector
    out = make()(jnp.array(0.5))
    assert out.shape == (), f"{name}: expected scalar output, got shape {out.shape}"


@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_finite(name, make):
    # no NaN or inf at t = 0, 0.5, 1
    model = make()
    for t in time_values:
        out = model(t)
        assert bool(jnp.isfinite(out)), f"{name}: non-finite output {out} at t={t}"


@pytest.mark.parametrize("name, make", ALL_CLASSES)
def test_output_is_float32(name, make):
    # downstream ODE solver expects float32 throughout
    out = make()(jnp.array(0.5))
    assert out.dtype == jnp.float32, f"{name}: expected float32, got {out.dtype}"


# ---------------------------------------------------------------------------
# Trainable classes: gradients must flow
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, make", TRAINABLE_CLASSES)
def test_gradients_flow(name, make):
    # autodiff must reach at least one internal parameter
    assert _has_nonzero_grad(make()), f"{name}: no non-zero gradient found"


# ---------------------------------------------------------------------------
# FixedConstant
# ---------------------------------------------------------------------------

def test_fixed_constant_returns_configured_value():
    # output must equal the value set in config, regardless of t
    model = FixedConstant(value=0.3, t_scale=1.0, key=key)
    for t in time_values:
        np.testing.assert_allclose(float(model(t)), 0.3, atol=1e-6)


def test_fixed_constant_has_no_trainable_array_leaves():
    # value is static=True so the pytree must have no array leaves to differentiate
    model = FixedConstant(value=0.3, t_scale=1.0, key=key)
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    assert leaves == [], "FixedConstant should have no trainable array leaves"


# ---------------------------------------------------------------------------
# BoundedConstant
# ---------------------------------------------------------------------------

def test_bounded_constant_output_in_bounds():
    # sigmoid transform must keep output strictly inside (lower, upper)
    lower, upper = 0.05, 0.8
    model = BoundedConstant(lower=lower, upper=upper, t_scale=1.0, key=key)
    out = float(model(jnp.array(0.0)))
    assert lower < out < upper, f"BoundedConstant output {out} not in ({lower}, {upper})"


def test_bounded_constant_value_property_matches_call():
    # .value property and __call__ must return the same number
    model = BoundedConstant(lower=0.05, upper=0.8, t_scale=1.0, key=key)
    np.testing.assert_allclose(float(model(jnp.array(0.0))), float(model.value), atol=1e-6)


# ---------------------------------------------------------------------------
# BoundedBelowConstant
# ---------------------------------------------------------------------------

def test_bounded_below_constant_output_positive():
    # softplus transform must guarantee output > 0 for any raw value
    model = BoundedBelowConstant(t_scale=1.0, key=key)
    for t in time_values:
        assert float(model(t)) > 0.0, "BoundedBelowConstant output must be positive"


# ---------------------------------------------------------------------------
# GeneralizedLogistic
# ---------------------------------------------------------------------------

def test_generalized_logistic_output_positive():
    # K > 0 and exp term > 0 so the curve must always be positive
    model = GeneralizedLogistic(t_scale=1.0, key=key)
    for t in time_values:
        out = float(model(t))
        assert out > 0.0, f"GeneralizedLogistic output {out} not positive at t={t}"


def test_generalized_logistic_properties_positive():
    # constrained properties use softplus/sigmoid so must be positive
    model = GeneralizedLogistic(t_scale=1.0, key=key)
    assert float(model.K) > 0
    assert float(model.B) > 0
    assert float(model.Q) > 0
    assert float(model.v) > 0


def test_generalized_logistic_K_in_bounds():
    # K is sigmoid-clamped to (lower, upper) -- prevents the unbounded-softplus
    # blowup previously observed (beta scaled 1.09->6.5 over training)
    lower, upper = 0.05, 2.0
    model = GeneralizedLogistic(lower=lower, upper=upper, t_scale=1.0, key=key)
    assert lower < float(model.K) < upper, f"GeneralizedLogistic.K {float(model.K)} not in ({lower}, {upper})"


# ---------------------------------------------------------------------------
# AsymmetricGaussian
# ---------------------------------------------------------------------------

def test_asymmetric_gaussian_properties_in_bounds():
    lower, upper, min_sigma, max_sigma = 0.05, 1.5, 0.05, 1.0
    model = AsymmetricGaussian(
        lower=lower, upper=upper, min_sigma=min_sigma, max_sigma=max_sigma, t_scale=1.0, key=key,
    )
    assert lower < float(model.K) < upper, f"AsymmetricGaussian.K {float(model.K)} not in ({lower}, {upper})"
    assert lower <= float(model.A) <= float(model.K), f"AsymmetricGaussian.A {float(model.A)} not in [{lower}, K]"
    assert 0.0 < float(model.M) < 1.0, f"AsymmetricGaussian.M {float(model.M)} not in (0, 1)"
    assert min_sigma < float(model.sigma_L) < max_sigma, "AsymmetricGaussian.sigma_L out of bounds"
    assert min_sigma < float(model.sigma_R) < max_sigma, "AsymmetricGaussian.sigma_R out of bounds"


def test_asymmetric_gaussian_output_in_bounds():
    # A <= output <= K everywhere: it's a bump between the floor and the peak
    lower, upper = 0.05, 1.5
    model = AsymmetricGaussian(lower=lower, upper=upper, t_scale=1.0, key=key)
    for t in time_values:
        out = float(model(t))
        assert float(model.A) - 1e-6 <= out <= float(model.K) + 1e-6, \
            f"AsymmetricGaussian output {out} not in [A, K] at t={t}"


# ---------------------------------------------------------------------------
# DoubleLogistic
# ---------------------------------------------------------------------------

def test_double_logistic_properties_in_bounds():
    lower, upper = 0.05, 1.5
    model = DoubleLogistic(lower=lower, upper=upper, t_scale=1.0, key=key)
    assert lower < float(model.K) < upper, f"DoubleLogistic.K {float(model.K)} not in ({lower}, {upper})"
    assert lower <= float(model.A) <= float(model.K), f"DoubleLogistic.A {float(model.A)} not in [{lower}, K]"
    assert 0.0 < float(model.M_L) < 1.0, f"DoubleLogistic.M_L {float(model.M_L)} not in (0, 1)"
    assert float(model.M_R) >= float(model.M_L), "DoubleLogistic.M_R must be >= M_L"


def test_double_logistic_output_in_bounds():
    # A <= output <= K everywhere: bump shaped by rise/fall sigmoids
    lower, upper = 0.05, 1.5
    model = DoubleLogistic(lower=lower, upper=upper, t_scale=1.0, key=key)
    for t in time_values:
        out = float(model(t))
        assert float(model.A) - 1e-6 <= out <= float(model.K) + 1e-6, \
            f"DoubleLogistic output {out} not in [A, K] at t={t}"


# ---------------------------------------------------------------------------
# Time convention: kinetic functions operate on the normalized integration
# time t in [0, 1], NOT physical (t * t_scale). Every other test above builds
# params with t_scale=1.0 -- the one value where t == t*t_scale, so the old
# `t_scaled = t * t_scale` bug (which pinned the transition to the window
# start) is invisible. These deliberately use t_scale != 1.
# ---------------------------------------------------------------------------

T_SCALE_REALISTIC = 22.0  # e.g. a ~22-index COVID training window


def test_asymmetric_gaussian_peak_not_pinned_to_window_start():
    # With M forced to 0.5, the bump peaks at normalized t=0.5 (mid-window).
    # Under the old `t * t_scale` convention it would peak at ~0.5/t_scale ~ 0.02,
    # i.e. squashed against the window start.
    model = AsymmetricGaussian(lower=0.05, upper=1.5, t_scale=T_SCALE_REALISTIC, key=key)
    model = eqx.tree_at(lambda m: m.x_M, model, jnp.asarray(0.0, dtype=jnp.float32))
    ts = jnp.linspace(0.0, 1.0, 201)
    peak_t = float(ts[int(jnp.argmax(jax.vmap(model)(ts)))])
    assert peak_t == pytest.approx(0.5, abs=0.05), \
        f"AsymmetricGaussian peak at t={peak_t}, expected ~0.5 -- transition looks pinned to window start"


@pytest.mark.parametrize("name, make_at", [
    ("GeneralizedLogistic", lambda ts: GeneralizedLogistic(t_scale=ts, key=key)),
    ("AsymmetricGaussian",  lambda ts: AsymmetricGaussian(lower=0.05, upper=1.5, t_scale=ts, key=key)),
    ("DoubleLogistic",      lambda ts: DoubleLogistic(lower=0.05, upper=1.5, t_scale=ts, key=key)),
])
def test_curve_over_normalized_grid_is_invariant_to_t_scale(name, make_at):
    # The shape the solver sees over its [0,1] grid must not depend on how many
    # raw indices that maps to -- the kinetic functions consume normalized time,
    # and init doesn't depend on t_scale. Under the old `t * t_scale` convention
    # the same [0,1] grid produced different curves for different t_scale.
    ts = jnp.linspace(0.0, 1.0, 101)
    curve_small = jax.vmap(make_at(1.0))(ts)
    curve_large = jax.vmap(make_at(50.0))(ts)
    np.testing.assert_allclose(
        np.asarray(curve_small), np.asarray(curve_large), rtol=1e-5, atol=1e-6,
        err_msg=f"{name}: curve over [0,1] changed with t_scale -- not operating on normalized time",
    )
