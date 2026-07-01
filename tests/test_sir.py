## purely testing SIR prior
# just as an example
import equinox as eqx
import jax
import jax.numpy as jnp
from src.priors.sir import PriorSir



class ConstantBeta(eqx.Module):
    value: jnp.ndarray

    def __call__(self, t):
        return self.value


def test_sir_disease_free_fixed_point_has_zero_rhs():
    prior = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(0),
        beta_model=ConstantBeta(jnp.array(0.5)),
        gamma_model=ConstantBeta(jnp.array(0.2)),
    )

    z = jnp.array([1.0, 0.0, 0.0])
    dz = prior.derivs(jnp.array(0.0), z)

    assert dz.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(dz)))
    assert bool(jnp.allclose(dz, jnp.zeros(3)))


def test_sir_rhs_conserves_population():
    prior = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(1),
        beta_model=ConstantBeta(jnp.array(0.5)),
        gamma_model=ConstantBeta(jnp.array(0.2)),
    )

    z = jnp.array([0.8, 0.1, 0.1])
    dz = prior.derivs(jnp.array(0.0), z)

    assert bool(jnp.all(jnp.isfinite(dz)))
    assert bool(jnp.allclose(jnp.sum(dz), 0.0, atol=1e-6))




def test_sir_rhs_has_expected_signs():
    prior = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(2),
        beta_model=ConstantBeta(jnp.array(0.5)),
        gamma_model=ConstantBeta(jnp.array(0.2)),
    )

    z = jnp.array([0.8, 0.1, 0.1])
    dz = prior.derivs(jnp.array(0.0), z)

    assert dz[0] < 0.0      # susceptible decreases
    assert dz[2] > 0.0      # recovered increases
    assert bool(jnp.allclose(jnp.sum(dz), 0.0, atol=1e-6))



def test_sir_base_flows_finite_dims():
    prior = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(0),
        beta_model=ConstantBeta(jnp.array(0.5)),
        gamma_model=ConstantBeta(jnp.array(0.2)),
    )

    z = jnp.array([0.8, 0.1, 0.1])
    flows = prior.base_flows(jnp.array(0.0), z)

    flows = jnp.asarray(flows)

    assert flows.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(flows)))