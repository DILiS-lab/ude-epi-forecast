## Tests for the SIR-with-quadratic-term prior (N-conservation experiment generator)
import equinox as eqx
import jax
import jax.numpy as jnp
from src.priors.sir import PriorSir
from src.priors.sir_quad import PriorSirQuad


class ConstantRate(eqx.Module):
    value: jnp.ndarray

    def __call__(self, t):
        return self.value


def _make(sigma, N=1.0, beta=0.5, gamma=0.2):
    return PriorSirQuad(
        N=N,
        t_scale=1.0,
        key=jax.random.PRNGKey(0),
        beta_model=ConstantRate(jnp.array(beta)),
        gamma_model=ConstantRate(jnp.array(gamma)),
        sigma_model=ConstantRate(jnp.array(sigma)),
    )


def test_sir_quad_conserves_population():
    prior = _make(sigma=0.3)
    z = jnp.array([0.8, 0.15, 0.05])
    dz = prior.derivs(jnp.array(0.0), z)

    assert dz.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(dz)))
    # the extra sigma/N S I^2 term is added to dI and subtracted from dS -> sum is zero
    assert bool(jnp.allclose(jnp.sum(dz), 0.0, atol=1e-6))


def test_sir_quad_reduces_to_sir_when_sigma_zero():
    z = jnp.array([0.8, 0.15, 0.05])
    quad = _make(sigma=0.0)
    sir = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(0),
        beta_model=ConstantRate(jnp.array(0.5)),
        gamma_model=ConstantRate(jnp.array(0.2)),
    )
    dz_quad = quad.derivs(jnp.array(0.0), z)
    dz_sir = sir.derivs(jnp.array(0.0), z)
    assert bool(jnp.allclose(dz_quad, dz_sir, atol=1e-6))


def test_sir_quad_extra_term_matches_closed_form():
    N, beta, gamma, sigma = 1.0, 0.5, 0.2, 0.3
    S, I, R = 0.8, 0.15, 0.05
    prior = _make(sigma=sigma, N=N, beta=beta, gamma=gamma)
    dz = prior.derivs(jnp.array(0.0), jnp.array([S, I, R]))

    incidence = beta / N * S * I
    quad = sigma / N * S * I * I
    recovery = gamma * I
    expected = jnp.array([-incidence - quad,
                          incidence + quad - recovery,
                          recovery])
    assert bool(jnp.allclose(dz, expected, atol=1e-6))


def test_sir_quad_has_expected_signs():
    prior = _make(sigma=0.3)
    z = jnp.array([0.8, 0.15, 0.05])
    dz = prior.derivs(jnp.array(0.0), z)
    assert dz[0] < 0.0      # susceptibles decrease (extra term makes this more negative)
    assert dz[2] > 0.0      # recovered increase
    assert bool(jnp.allclose(jnp.sum(dz), 0.0, atol=1e-6))
