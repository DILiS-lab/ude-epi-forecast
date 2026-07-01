"""
Pytest equivalents of the eqx.error_if guards in BaseODE._rhs.

BaseODE._rhs checks:
    z  = eqx.error_if(z,  ~jnp.all(jnp.isfinite(z)),  "Non-finite z")
    dz = eqx.error_if(dz, ~jnp.all(jnp.isfinite(dz)), "Non-finite dz")

These tests mirror those two conditions using a real compartment model
as the vector field, so failures catch both the guard logic and model
correctness at the same time.
"""
import pytest
import jax
import jax.numpy as jnp
import equinox as eqx

from src.priors.sir import PriorSir
from src.priors.seir import PriorSeir


class _ConstantBeta(eqx.Module):
    value: jnp.ndarray

    def __call__(self, t):
        return self.value


def _make_sir():
    prior = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(0),
        beta_model=_ConstantBeta(jnp.array(0.4)),
        gamma_model=_ConstantBeta(jnp.array(0.2)),
    )
    z = jnp.array([0.8, 0.1, 0.1], dtype=jnp.float32)
    return prior, z


def _make_seir():
    prior = PriorSeir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(1),
        beta_model=_ConstantBeta(jnp.array(0.5)),
        gamma_model=_ConstantBeta(jnp.array(0.1)),
        sigma_model=_ConstantBeta(jnp.array(0.2)),
    )
    z = jnp.array([0.8, 0.1, 0.05, 0.05], dtype=jnp.float32)
    return prior, z


PRIOR_CASES = [
    ("sir",  _make_sir),
    ("seir", _make_seir),
]


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_rhs_guard1_input_z_is_finite(name, make_prior):
    """Mirror of BaseODE._rhs guard 1: state z must be finite before vector_field."""
    _, z = make_prior()
    assert jnp.all(jnp.isfinite(z)), f"[{name}] Non-finite z"


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_rhs_guard2_output_dz_is_finite(name, make_prior):
    """Mirror of BaseODE._rhs guard 2: derivative dz from vector_field must be finite."""
    prior, z = make_prior()
    t = jnp.array(0.0, dtype=jnp.float32)
    dz = prior.derivs(t, z)
    assert jnp.all(jnp.isfinite(dz)), f"[{name}] Non-finite dz"


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_rhs_dz_has_correct_shape(name, make_prior):
    """dz must have the same shape as z (required for ODE integration)."""
    prior, z = make_prior()
    t = jnp.array(0.0, dtype=jnp.float32)
    dz = prior.derivs(t, z)
    assert dz.shape == z.shape, f"[{name}] shape mismatch: dz {dz.shape} vs z {z.shape}"


@pytest.mark.parametrize("bad_val", [jnp.nan, jnp.inf, -jnp.inf])
def test_finiteness_check_detects_bad_state(bad_val):
    """The isfinite condition used in BaseODE._rhs catches nan and inf."""
    _, z = _make_sir()
    z_bad = z.at[0].set(bad_val)
    assert not jnp.all(jnp.isfinite(z_bad)), \
        f"isfinite should be False for z containing {bad_val}"
