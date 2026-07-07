"""
Unit tests for make_nn_input's t / z / tz input-construction modes.

    t   nn_input_mode="time",       autonomous=False  -> input = [t]
    z   autonomous=True                                -> input = z
                                                           (nn_input_mode is
                                                           ignored -- the
                                                           autonomous branch
                                                           returns early)
    tz  nn_input_mode="full_state", autonomous=False  -> input = [t, *z]

These check the plumbing itself: correct shape/content per mode, and that
each mode is insensitive to the input it's supposed to exclude (t-only must
not see z, z-only must not see t).
"""
import jax.numpy as jnp
import numpy as np
import pytest

from src.models.model_utils.nn_utils import make_nn_input

T = jnp.array(0.5)
Z = jnp.array([1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("autonomous, mode, expected_shape", [
    (False, "time",       (1,)),
    (True,  "full_state", Z.shape),   # mode ignored when autonomous
    (False, "full_state", (Z.shape[0] + 1,)),
])
def test_input_shape(autonomous, mode, expected_shape):
    out = make_nn_input(T, Z, autonomous, mode)
    assert out.shape == expected_shape


# ---------------------------------------------------------------------------
# content
# ---------------------------------------------------------------------------

def test_time_mode_content_is_just_t():
    out = make_nn_input(T, Z, autonomous=False, nn_input_mode="time")
    np.testing.assert_allclose(np.asarray(out), [0.5])


def test_z_mode_content_is_just_z():
    out = make_nn_input(T, Z, autonomous=True, nn_input_mode="full_state")
    np.testing.assert_allclose(np.asarray(out), np.asarray(Z))


def test_tz_mode_content_is_t_then_z():
    out = make_nn_input(T, Z, autonomous=False, nn_input_mode="full_state")
    np.testing.assert_allclose(np.asarray(out), [0.5, 1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# each mode must be insensitive to the input it's supposed to exclude
# ---------------------------------------------------------------------------

def test_time_mode_ignores_z():
    z_other = jnp.array([-9.0, 42.0, 0.1])
    out_a = make_nn_input(T, Z, autonomous=False, nn_input_mode="time")
    out_b = make_nn_input(T, z_other, autonomous=False, nn_input_mode="time")
    np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))


def test_z_mode_ignores_t():
    t_other = jnp.array(99.0)
    out_a = make_nn_input(T, Z, autonomous=True, nn_input_mode="full_state")
    out_b = make_nn_input(t_other, Z, autonomous=True, nn_input_mode="full_state")
    np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))


def test_z_mode_ignores_nn_input_mode():
    # autonomous=True short-circuits before nn_input_mode is even read
    out_time = make_nn_input(T, Z, autonomous=True, nn_input_mode="time")
    out_full = make_nn_input(T, Z, autonomous=True, nn_input_mode="full_state")
    np.testing.assert_array_equal(np.asarray(out_time), np.asarray(out_full))


def test_tz_mode_depends_on_t():
    out_a = make_nn_input(T, Z, autonomous=False, nn_input_mode="full_state")
    out_b = make_nn_input(jnp.array(0.9), Z, autonomous=False, nn_input_mode="full_state")
    assert not np.allclose(np.asarray(out_a), np.asarray(out_b))


def test_tz_mode_depends_on_z():
    z_other = jnp.array([-9.0, 42.0, 0.1])
    out_a = make_nn_input(T, Z, autonomous=False, nn_input_mode="full_state")
    out_b = make_nn_input(T, z_other, autonomous=False, nn_input_mode="full_state")
    assert not np.allclose(np.asarray(out_a), np.asarray(out_b))


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        make_nn_input(T, Z, autonomous=False, nn_input_mode="bogus")
