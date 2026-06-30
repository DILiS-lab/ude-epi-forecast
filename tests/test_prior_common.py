import pytest
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.priors.sir import PriorSir
from src.priors.seir import PriorSeir
# from src.priors.seiar import PriorSeiar


class ConstantBeta(eqx.Module):
    value: jnp.ndarray

    def __call__(self, t):
        return self.value



def make_seir():
    prior = PriorSeir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(1),
        beta_model=ConstantBeta(jnp.array(0.5)),
    )
    z = jnp.array([0.8, 0.1, 0.05, 0.05])
    return prior, z



def make_sir():
    prior = PriorSir(
        N=1.0,
        t_scale=1.0,
        key=jax.random.PRNGKey(0),
        beta_model=ConstantBeta(jnp.array(0.5)),
    )
    z = jnp.array([0.8, 0.1, 0.1])
    return prior, z


PRIOR_CASES = [
    ("sir", make_sir),
    # ("seir", make_seir),
    # ("seiar", make_seiar),
]


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_prior_rhs_is_finite_and_has_correct_shape(name, make_prior):
    prior, z = make_prior()

    dz = prior.derivs(jnp.array(0.0), z)

    assert dz.shape == z.shape
    assert bool(jnp.all(jnp.isfinite(dz)))


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_prior_rhs_conserves_population(name, make_prior):
    prior, z = make_prior()

    dz = prior.derivs(jnp.array(0.0), z)

    np.testing.assert_allclose(
        np.asarray(jnp.sum(dz)),
        0.0,
        atol=1e-6,
    )



@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_prior_base_flows_are_finite_if_present(name, make_prior):
    prior, z = make_prior()

    if not hasattr(prior, "base_flows"):
        pytest.skip(f"{name} has no base_flows method")

    flows = prior.base_flows(jnp.array(0.0), z)

    # base_flows may return a tuple like (incidence, recovery).
    # Convert it into one JAX array before applying JAX array operations.
    flows = jnp.asarray(flows)

    assert bool(jnp.all(jnp.isfinite(flows)))
    assert bool(jnp.all(flows >= 0.0))