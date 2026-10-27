"""
Tests common to all compartment models
"""
import dataclasses
import pytest
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
# local
from src.priors import (
    PriorSi, PriorSir, PriorSis, PriorSeis, PriorSirs,
    PriorSeirs, PriorSiar, PriorSeiar, PriorSeir, PriorSepiar,
)
# pylint: disable=missing-function-docstring

class ConstantKineticPara(eqx.Module):
    """
    Just for pytest
    """
    value: jnp.ndarray

    def __call__(self):
        return jnp.asarray(self.value)



def make_si():
    prior = PriorSi(
        N = 1.0,
        key = jax.random.PRNGKey(1),
        beta=ConstantKineticPara(0.5),
    )
    z = jnp.array([0.8, 0.2])
    return prior, z


def make_sir():
    prior = PriorSir(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(0.5),
        gamma=ConstantKineticPara(0.2),
    )
    z = jnp.array([0.8, 0.1, 0.1])
    return prior, z



def make_seir():
    prior = PriorSeir(
        N=1.0,
        key=jax.random.PRNGKey(1),
        beta=ConstantKineticPara(0.5),
        gamma=ConstantKineticPara(0.2),
        sigma=ConstantKineticPara(0.2),
    )
    z = jnp.array([0.8, 0.1, 0.05, 0.05])
    return prior, z


def make_siar():
    prior = PriorSiar(
        N = 1.0,
        key=jax.random.PRNGKey(1),
        beta_I=ConstantKineticPara(0.5),
        beta_A=ConstantKineticPara(0.5),
        gamma_I=ConstantKineticPara(0.2),
        gamma_A=ConstantKineticPara(0.2),
        prob_symptom=ConstantKineticPara(0.5),
    )
    z = jnp.array([0.8,0.1, 0.05, 0.05]
                  )
    return prior, z


def make_sis():
    prior = PriorSis(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(0.5),
        gamma=ConstantKineticPara(0.2),
    )
    z = jnp.array([0.8, 0.2])
    return prior, z


def make_seis():
    prior = PriorSeis(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(0.5),
        gamma=ConstantKineticPara(0.2),
        sigma=ConstantKineticPara(0.3),
    )
    z = jnp.array([0.7, 0.2, 0.1])
    return prior, z


def make_sirs():
    prior = PriorSirs(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(0.5),
        gamma=ConstantKineticPara(0.2),
        omega=ConstantKineticPara(0.1),
    )
    z = jnp.array([0.7, 0.2, 0.1])
    return prior, z


def make_seirs():
    prior = PriorSeirs(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta=ConstantKineticPara(0.5),
        gamma=ConstantKineticPara(0.2),
        sigma=ConstantKineticPara(0.3),
        omega=ConstantKineticPara(0.1),
    )
    z = jnp.array([0.6, 0.2, 0.1, 0.1])
    return prior, z


def make_seiar():
    prior = PriorSeiar(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta_I=ConstantKineticPara(0.5),
        beta_A=ConstantKineticPara(0.3),
        gamma_I=ConstantKineticPara(0.2),
        gamma_A=ConstantKineticPara(0.2),
        sigma=ConstantKineticPara(0.3),
        prob_symptom=ConstantKineticPara(0.4),
    )
    z = jnp.array([0.5, 0.2, 0.1, 0.1, 0.1])
    return prior, z


def make_sepiar():
    prior = PriorSepiar(
        N=1.0,
        key=jax.random.PRNGKey(0),
        beta_I=ConstantKineticPara(0.5),
        beta_A=ConstantKineticPara(0.3),
        beta_P=ConstantKineticPara(0.4),
        kappa=ConstantKineticPara(0.5),
        sigma=ConstantKineticPara(0.3),
        gamma_I=ConstantKineticPara(0.2),
        gamma_A=ConstantKineticPara(0.2),
        prob_symptom=ConstantKineticPara(0.4),
    )
    z = jnp.array([0.5, 0.15, 0.1, 0.1, 0.1, 0.05])
    return prior, z


PRIOR_CASES = [
    ("si", make_si),
    ("sir", make_sir),
    ("sis", make_sis),
    ("seis", make_seis),
    ("sirs", make_sirs),
    ("seirs", make_seirs),
    ("siar", make_siar),
    ("seiar", make_seiar),
    ("seir", make_seir),
    ("sepiar", make_sepiar),
]

# global shape chekc
@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_prior_rhs_is_finite_and_has_correct_shape(name, make_prior):
    """
    derivs(t,z).shape == z.shape
    """
    prior, z = make_prior()
    dz = prior.derivs(jnp.array(0.0), z)

    assert dz.shape == z.shape
    assert bool(jnp.all(jnp.isfinite(dz)))



# N conserved
@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_prior_rhs_conserves_population(name, make_prior):
    prior, z = make_prior()

    dz = prior.derivs(jnp.array(0.0), z)

    np.testing.assert_allclose(
        np.asarray(jnp.sum(dz)),
        0.0,
        atol=1e-6,
    )


# flows finite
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


def _kinetic_model_fields(prior):
    # kinetic parameters are the only eqx.Module-typed fields a prior declares
    # (everything else, e.g. N, is a plain float) -- there's no more naming
    # convention (no _model suffix) to tell them apart by name alone.
    return {f.name for f in dataclasses.fields(prior) if f.type is eqx.Module}


# every kinetic model is reachable through kinetic_parameter_names
@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_every_kinetic_model_is_exposed(name, make_prior):
    """
    Each kinetic-parameter field held by a prior must appear in kinetic_parameter_names.

    src/models/ude.py builds the parameter-level correction tuple from
    kinetic_parameter_names, so a model missing from it can never be
    NN-corrected and is silently absent from logging and diagnostics.
    """
    prior, _ = make_prior()

    exposed = set(prior.kinetic_parameter_names)

    assert _kinetic_model_fields(prior) == exposed


# kinetic tuple ordering contract
@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_kinetic_tuple_order_matches_base_flows(name, make_prior):
    """
    Rebuilding the kinetic tuple in kinetic_parameter_names order and passing
    it back must reproduce the default flows. ude.py relies on this ordering
    when it hands a corrected tuple to base_flows.
    """
    prior, z = make_prior()
    t = jnp.array(0.0)

    kinetic = tuple(
        getattr(prior, n)() for n in prior.kinetic_parameter_names
    )

    np.testing.assert_allclose(
        np.asarray(jnp.asarray(prior.base_flows(t, z, None, kinetic))),
        np.asarray(jnp.asarray(prior.base_flows(t, z))),
        rtol=1e-6,
    )




# state order: state_names matches the z order used in base_flows / rhs
@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_state_names_order_matches_S_I(name, make_prior):
    """
    z built by name through state_names gives the dynamics to the correct latent states.
    1) everyone in "S", nobody infected: nothing happens (disease-free state).
    2) mostly "S", a few in "I": "S" goes down (infection takes from S).
    If state_names put S or I at the wrong index, z0 values placed by name
    would land in the wrong compartments; one of (a), (b) fails.
    """
    prior, _ = make_prior()
    names = prior.state_names
    # indices corresponding to the state names S and I
    s_idx, i_idx = names.index("S"), names.index("I")
    t = jnp.array(0.0)

    z_disease_free = jnp.zeros(len(names)).at[s_idx].set(1.0)
    np.testing.assert_allclose(np.asarray(prior.derivs(t, z_disease_free)), 0.0, atol=1e-7)

    z_outbreak = jnp.zeros(len(names)).at[s_idx].set(0.9).at[i_idx].set(0.1)
    assert prior.derivs(t, z_outbreak)[s_idx] < 0
