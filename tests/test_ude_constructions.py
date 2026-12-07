"""
Tests for the named UDE constructions (CONSTRUCTIONS in ude_consistency.py).

1. Names: each construction name stands for one interaction level and type;
   any other name is rejected.
2. Formulas: each construction's link turns a network output u into the
   corrected value its formula says, and u = 0 gives the uncorrected value back.
3. Bounds: a corrected kinetic parameter stays inside its own (lower, upper).
4. Built models: an architecture config builds a UDE carrying its construction.
5. Full vector field: process and parameter corrections conserve the population,
   the derivative constructions do not (by choice), and gradients through the links
   are finite.
(
NOTE: @pytest.mark.parametrize(...) means run the following tests for each entry of (...)
"""
import os

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

# importing run_forecast registers the ${...} resolvers the configs use (section 4)
import run_forecast ### this isn't actually unused, the resolvers are used
from src.data import load_preprocess, build_exp_data
from src.models.ude import UDE
from src.priors.sir import PriorSir
from src.models.model_utils.ude_consistency import (
    CONSTRUCTIONS,
    LINKS,
    PARAMETER_LINKS,
    construction_factory,
    parameter_links,
)

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))

# fixed random seed for every prior and model built in these tests
KEY = jax.random.PRNGKey(0)

# config-style bounds of the kinetic parameters corrected below
LOWER, UPPER = 0.05, 2.0

PARAMETER_CONSTRUCTIONS = ["parameter_perturbative", "parameter_additive"]
# constructions assembled through the prior (image of the stoichiometry / assembly map),
# so they conserve the population (N)
CONSERVING = PARAMETER_CONSTRUCTIONS + ["process_perturbative", "process_replacement"]
# constructions that correct something (all except "none")
CORRECTING = CONSERVING + ["derivative_additive", "derivative_perturbative"] # violate N cons


# SIR state used for the full vector field: S, I, R with N = 1
Z_SIR = jnp.array([0.7, 0.2, 0.1]) # latent state
T0 = jnp.asarray(0.0)


# --- test helpers --------------------------------------------------------------

class _ConstantKineticPara(eqx.Module):
    """
    Stand-in kinetic parameter: a fixed value with config-style bounds.
    not trainable (always returns value)
    """
    value: jnp.ndarray
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)

    def __call__(self):
        return jnp.asarray(self.value)


class _ConstantNN(eqx.Module):
    """Correction NN: ignores its input, returns a fixed output."""
    output: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.output)


def _interaction(construction, x, u, alpha=1.0, lower=LOWER, upper=UPPER):
    """
    Correct a single value x with network output u, using `construction`.

    Builds a bare UDE with object.__new__ (skipping __init__, which needs data
    and Hydra configs) and sets only the fields UDE.interaction reads.
    Parameter constructions get a link onto (lower, upper).
    """
    level, interaction_type = CONSTRUCTIONS[construction]
    if level == "parameter":
        link = PARAMETER_LINKS[construction](lower, upper)
    else:
        link = LINKS[construction]
    ude = object.__new__(UDE)
    for name, val in [("active_idx", (0,)), ("active_alpha", (alpha,)),
                      ("interaction_level", level), ("interaction_type", interaction_type),
                      ("links", (link,))]:
        object.__setattr__(ude, name, val)
    return float(ude.interaction(jnp.array([x]), (jnp.asarray(u),))[0])


def _sir_ude(construction, u):
    """
    SIR UDE whose network always outputs u, correcting index 0 at its level
    (the incidence process, beta, or dS).

    Built with object.__new__ like _interaction; sets only the fields
    UDE.physical_rhs reads.

    if branching is mirroring ude.py
    """
    level, interaction_type = CONSTRUCTIONS[construction]



    prior = PriorSir(N=1.0, key=KEY,
                     beta=_ConstantKineticPara(jnp.asarray(0.5), LOWER, UPPER),
                     gamma=_ConstantKineticPara(jnp.asarray(0.2), LOWER, UPPER))

    active_idx = (0,) # index of non-zero alpha


    if level == "parameter":
        links = parameter_links(construction, prior, active_idx)
    else:
        links = (LINKS[construction],)
    ude = object.__new__(UDE)
    for name, val in [("prior", prior), ("N", 1.0), ("autonomous", False),
                      ("nn_input_mode", "full_state"),
                      ("nn_raw", (_ConstantNN(u),)),
                      ("active_idx", active_idx), ("active_alpha", (1.0,)),
                      ("interaction_level", level), ("interaction_type", interaction_type),
                      ("links", links)]:
        object.__setattr__(ude, name, val)
    return ude


def _build_sir_model(architecture: str, overrides=()):
    """SIR model built from an prior architecture config, as run_forecast.py builds it."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            f"architecture={architecture}", "priors=sir", "data=early_covid_no_scaling",
            *overrides,
        ])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return instantiate(cfg.architecture.model, _partial_=True)(
        key=KEY,
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )


def _expected_logit(p, u):
    """parameter_perturbative by hand: map p onto the real line (logit),
    add u, map back into (LOWER, UPPER)."""
    x = np.log((p - LOWER) / (UPPER - p))
    return LOWER + (UPPER - LOWER) * float(jax.nn.sigmoid(x + u))


def _expected_two_sided_softplus(p, u):
    """parameter_additive by hand: map p onto the real line (inverse two-sided
    softplus), add u, map back into (LOWER, UPPER)."""
    width = UPPER - LOWER
    x = np.log(np.expm1(p - LOWER)) - np.log(-np.expm1(p - LOWER - width))
    return float(LOWER + jax.nn.softplus(x + u) - jax.nn.softplus(x + u - width))


# --- 1. names ------------------------------------------------------------------
# three arguements for the tests

@pytest.mark.parametrize("name, level, interaction_type", [
    ("process_perturbative",   "process",   "perturbative"),
    ("process_replacement",    "process",   "replacement"),
    ("parameter_perturbative", "parameter", "perturbative"),
    ("parameter_additive",     "parameter", "additive"),
    ("derivative_additive",    "deriv",     "additive"),
    ("derivative_perturbative", "deriv",    "perturbative"),
])
def test_construction_names_map_to_their_level_and_type(name, level, interaction_type):
    assert construction_factory(name) == (level, interaction_type)


def test_none_is_a_pure_prior_with_no_interaction_type():
    _, interaction_type = construction_factory("none")
    assert interaction_type is None


@pytest.mark.parametrize("name", ["gating", "process_gating",
                                  "derivative_replacement", "parameter_replacement"])
def test_unnamed_pairings_are_rejected(name):
    with pytest.raises(ValueError, match="Unknown construction"):
        construction_factory(name)


def test_every_construction_has_a_link():
    assert set(LINKS) | set(PARAMETER_LINKS) == set(CONSTRUCTIONS)


# --- 2. formulas ---------------------------------------------------------------

@pytest.mark.parametrize("construction, x, u, expected", [
    # perturbative: x * exp(u), positive even where x * (1 + u) was negative
    ("process_perturbative",   0.5,  -1.5, 0.5 * np.exp(-1.5)),

    # parameters: added on the real line, mapped back into (LOWER, UPPER)
    ("parameter_perturbative", 0.5,  -1.5, _expected_logit(0.5, -1.5)),

    #parameter additive x + u
    ("parameter_additive",     0.5,  -3.0, _expected_two_sided_softplus(0.5, -3.0)),

    # derivative additive: x + u
    ("derivative_additive",    -0.3,  0.4, 0.1),

    # derivative perturbative: x * exp(u), keeps the sign of the derivative
    ("derivative_perturbative", -0.3, 0.4, -0.3 * np.exp(0.4)),

    # replacement: softplus(u), x discarded
    ("process_replacement",    0.5,  -2.0, float(jax.nn.softplus(-2.0))),
])


def test_link_gives_the_construction_formula(construction, x, u, expected):
    assert np.isclose(_interaction(construction, x, u), expected, rtol=1e-6)


@pytest.mark.parametrize("construction", [
    "process_perturbative", "parameter_perturbative", "parameter_additive", "derivative_additive",
    "derivative_perturbative",
])
def test_zero_network_output_recovers_the_prior(construction):
    """u = 0 gives the uncorrected value back (replacement discards it, so it is excluded)."""
    assert np.isclose(_interaction(construction, 0.5, 0.0), 0.5, rtol=1e-6)


# --- 3. bounds -----------------------------------------------------------------
# these make the tests below run on the cartesian product of the two parameterisations
# parameter_perturb u=-50 , parameter_perturb u=-5 , ..... para_add u=-50 , para_add u=-5.....
@pytest.mark.parametrize("construction", PARAMETER_CONSTRUCTIONS)
@pytest.mark.parametrize("u", [-50.0, -5.0, 5.0, 50.0])
def test_corrected_parameter_stays_inside_its_bounds(construction, u):
    corrected = _interaction(construction, 0.5, u)
    assert LOWER <= corrected <= UPPER


@pytest.mark.parametrize("construction", PARAMETER_CONSTRUCTIONS)
def test_a_probability_stays_a_probability(construction):
    """e.g. prob_symptom = 0.5 with bounds (0, 1): a large correction stays below 1
    (unbounded perturbative used to give 0.5 * e = 1.36 at u = 1)."""
    for u in (1.0, 10.0, -10.0):
        assert 0.0 <= _interaction(construction, 0.5, u, lower=0.0, upper=1.0) <= 1.0


@pytest.mark.parametrize("construction", PARAMETER_CONSTRUCTIONS)
def test_base_value_on_a_bound_is_rejected(construction):
    """A fixed parameter sitting exactly on a bound has no finite link_inv."""
    prior = PriorSir(N=1.0, key=KEY,
                     beta=_ConstantKineticPara(jnp.asarray(LOWER), LOWER, UPPER),
                     gamma=_ConstantKineticPara(jnp.asarray(0.2), LOWER, UPPER))
    with pytest.raises(ValueError, match="not strictly inside"):
        parameter_links(construction, prior, (0,))


# --- 4. built models -----------------------------------------------------------

@pytest.mark.parametrize("architecture, construction, level, interaction_type", [
    ("process_perturbative",   "process_perturbative",   "process",   "perturbative"),
    ("process_replacement",    "process_replacement",    "process",   "replacement"),
    ("parameter_perturbative", "parameter_perturbative", "parameter", "perturbative"),
    ("parameter_additive",     "parameter_additive",     "parameter", "additive"),
    ("derivative_additive",    "derivative_additive",    "deriv",     "additive"),
    ("derivative_perturbative", "derivative_perturbative", "deriv",   "perturbative"),
    ("pure_prior",             "none",                   "process",   None),
])
def test_architecture_builds_with_its_construction(architecture, construction, level,
                                                   interaction_type):
    model = _build_sir_model(architecture)
    assert (model.construction, model.interaction_level, model.interaction_type) == \
        (construction, level, interaction_type)


def test_unknown_construction_fails_when_the_model_is_built():
    with pytest.raises(Exception, match="Unknown construction"):
        _build_sir_model("process_perturbative",
                         overrides=["architecture.model.construction=process_gating"])


# --- 5. full vector field ------------------------------------------------------

@pytest.mark.parametrize("construction", CONSERVING)
@pytest.mark.parametrize("u", [-3.0, 0.0, 0.7, 3.0])
def test_process_and_parameter_corrections_conserve_population(construction, u):
    """Assembled through the prior, so sum(dz/dt) = 0 whatever the network outputs."""
    dz = _sir_ude(construction, jnp.asarray(u)).physical_rhs(T0, Z_SIR)
    assert np.isclose(float(jnp.sum(dz)), 0.0, atol=1e-6)


@pytest.mark.parametrize("u", [-3.0, 0.7, 3.0])
def test_derivative_additive_changes_population_by_its_correction(u):
    """Non-conservative by choice: u is added to dS/dt and nothing balances it,
    so sum(dz/dt) = u."""
    dz = _sir_ude("derivative_additive", jnp.asarray(u)).physical_rhs(T0, Z_SIR)
    assert np.isclose(float(jnp.sum(dz)), u, atol=1e-6)


@pytest.mark.parametrize("u", [-3.0, 0.7, 3.0])
def test_derivative_perturbative_changes_population_by_its_correction(u):
    """Non-conservative by choice: dS/dt is scaled by exp(u) and nothing balances it,
    so sum(dz/dt) = dS/dt * (exp(u) - 1)."""
    dS = _sir_ude("derivative_additive", jnp.asarray(0.0)).physical_rhs(T0, Z_SIR)[0]
    dz = _sir_ude("derivative_perturbative", jnp.asarray(u)).physical_rhs(T0, Z_SIR)
    assert np.isclose(float(jnp.sum(dz)), float(dS) * np.expm1(u), atol=1e-6)


@pytest.mark.parametrize("construction", CORRECTING)
@pytest.mark.parametrize("u", [-2.0, 0.0, 2.0])
def test_vector_field_gradient_is_finite(construction, u):
    """Training differentiates the vector field through the link; it must stay finite."""
    def loss(v):
        return jnp.sum(_sir_ude(construction, v).physical_rhs(T0, Z_SIR) ** 2)

    grad = jax.grad(loss)(jnp.asarray(u))
    assert bool(jnp.isfinite(grad))
