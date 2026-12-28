"""
Standalone finiteness checks for compartment-model vector fields.

BaseODE._rhs used to carry eqx.error_if guards on z and dz. They were
removed deliberately: error_if forces a host callback on trigger, paid
on every RHS evaluation, and during priors x architecture x lr sweeps
one bad config raising mid-run would kill the whole sweep rather than
just producing a bad/NaN result for that one config.

These tests check the same isfinite/shape invariants directly against a
real compartment model, without embedding the check in the hot path.
"""
import pytest
import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx

from src.priors.base_compartment_model import CompartmentModelBase
from src.priors.si import PriorSi
from src.priors.sir import PriorSir
from src.priors.sis import PriorSis
from src.priors.seis import PriorSeis
from src.priors.sirs import PriorSirs
from src.priors.seirs import PriorSeirs
from src.priors.siar import PriorSiar
from src.priors.seiar import PriorSeiar
from src.priors.seir import PriorSeir
from src.priors.sepiar import PriorSepiar
from src.models.ude import UDE
from src.models.model_utils.ude_consistency import CONSTRUCTIONS, LINKS, parameter_links
from src.data.data_structures import make_series_data
from src.data.data_scalings import IdentityScaler

# key is split but never consumed here: instantiate_kinetic only uses it when
# handed a hydra DictConfig, and every kinetic param below is already a built
# _ConstantKineticPara -- so one shared constant is exactly as good as distinct
# per-prior seeds.
_KEY = jax.random.PRNGKey(0)


class _ConstantKineticPara(eqx.Module):
    value: jnp.ndarray
    # wide config-style bounds, read by the parameter constructions' links
    lower: float = eqx.field(static=True, default=0.0)
    upper: float = eqx.field(static=True, default=10.0)

    def __call__(self):
        return self.value


def _make_si():
    prior = PriorSi(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.5)),
    )
    z = jnp.array([0.8, 0.2], dtype=jnp.float32)
    return prior, z


def _make_sir():
    prior = PriorSir(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.4)),
        gamma=_ConstantKineticPara(jnp.array(0.2)),
    )
    z = jnp.array([0.8, 0.1, 0.1], dtype=jnp.float32)
    return prior, z


def _make_sis():
    prior = PriorSis(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.5)),
        gamma=_ConstantKineticPara(jnp.array(0.2)),
    )
    z = jnp.array([0.8, 0.2], dtype=jnp.float32)
    return prior, z


def _make_seis():
    prior = PriorSeis(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.5)),
        gamma=_ConstantKineticPara(jnp.array(0.2)),
        sigma=_ConstantKineticPara(jnp.array(0.3)),
    )
    z = jnp.array([0.7, 0.2, 0.1], dtype=jnp.float32)
    return prior, z


def _make_sirs():
    prior = PriorSirs(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.5)),
        gamma=_ConstantKineticPara(jnp.array(0.2)),
        omega=_ConstantKineticPara(jnp.array(0.1)),
    )
    z = jnp.array([0.7, 0.2, 0.1], dtype=jnp.float32)
    return prior, z


def _make_seirs():
    prior = PriorSeirs(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.5)),
        gamma=_ConstantKineticPara(jnp.array(0.2)),
        sigma=_ConstantKineticPara(jnp.array(0.3)),
        omega=_ConstantKineticPara(jnp.array(0.1)),
    )
    z = jnp.array([0.6, 0.2, 0.1, 0.1], dtype=jnp.float32)
    return prior, z


def _make_siar():
    prior = PriorSiar(
        N=1.0,
        key=_KEY,
        beta_I=_ConstantKineticPara(jnp.array(0.5)),
        beta_A=_ConstantKineticPara(jnp.array(0.5)),
        gamma_I=_ConstantKineticPara(jnp.array(0.2)),
        gamma_A=_ConstantKineticPara(jnp.array(0.2)),
        prob_symptom=_ConstantKineticPara(jnp.array(0.5)),
    )
    z = jnp.array([0.8, 0.1, 0.05, 0.05], dtype=jnp.float32)
    return prior, z


def _make_seiar():
    prior = PriorSeiar(
        N=1.0,
        key=_KEY,
        beta_I=_ConstantKineticPara(jnp.array(0.5)),
        beta_A=_ConstantKineticPara(jnp.array(0.3)),
        gamma_I=_ConstantKineticPara(jnp.array(0.2)),
        gamma_A=_ConstantKineticPara(jnp.array(0.2)),
        sigma=_ConstantKineticPara(jnp.array(0.3)),
        prob_symptom=_ConstantKineticPara(jnp.array(0.4)),
    )
    z = jnp.array([0.5, 0.2, 0.1, 0.1, 0.1], dtype=jnp.float32)
    return prior, z


def _make_seir():
    prior = PriorSeir(
        N=1.0,
        key=_KEY,
        beta=_ConstantKineticPara(jnp.array(0.5)),
        gamma=_ConstantKineticPara(jnp.array(0.1)),
        sigma=_ConstantKineticPara(jnp.array(0.2)),
    )
    z = jnp.array([0.8, 0.1, 0.05, 0.05], dtype=jnp.float32)
    return prior, z


def _make_sepiar():
    prior = PriorSepiar(
        N=1.0,
        key=_KEY,
        beta_I=_ConstantKineticPara(jnp.array(0.5)),
        beta_A=_ConstantKineticPara(jnp.array(0.3)),
        beta_P=_ConstantKineticPara(jnp.array(0.4)),
        kappa=_ConstantKineticPara(jnp.array(0.5)),
        sigma=_ConstantKineticPara(jnp.array(0.3)),
        gamma_I=_ConstantKineticPara(jnp.array(0.2)),
        gamma_A=_ConstantKineticPara(jnp.array(0.2)),
        prob_symptom=_ConstantKineticPara(jnp.array(0.4)),
    )
    z = jnp.array([0.5, 0.15, 0.1, 0.1, 0.1, 0.05], dtype=jnp.float32)
    return prior, z


PRIOR_CASES = [
    ("si",     _make_si),
    ("sir",    _make_sir),
    ("sis",    _make_sis),
    ("seis",   _make_seis),
    ("sirs",   _make_sirs),
    ("seirs",  _make_seirs),
    ("siar",   _make_siar),
    ("seiar",  _make_seiar),
    ("seir",   _make_seir),
    ("sepiar", _make_sepiar),
]


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_rhs_guard1_input_z_is_finite(name, make_prior):
    """State z must be finite before vector_field."""
    _, z = make_prior()
    assert jnp.all(jnp.isfinite(z)), f"[{name}] Non-finite z"


@pytest.mark.parametrize("name, make_prior", PRIOR_CASES)
def test_rhs_guard2_output_dz_is_finite(name, make_prior):
    """Derivative dz from vector_field must be finite."""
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
    """isfinite catches nan and inf, the condition these tests rely on."""
    _, z = _make_sir()
    z_bad = z.at[0].set(bad_val)
    assert not jnp.all(jnp.isfinite(z_bad)), \
        f"isfinite should be False for z containing {bad_val}"


#-------------------------------------------------------------------#
# Full-solve finiteness:
# was checked in base_ode , but removed for computational cost
#-------------------------------------------------------------------#

class _ConstantNN(eqx.Module):
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


def _make_solve_ready_ude(prior: CompartmentModelBase,
                          z0: jax.Array,
                          active_idx: tuple[int, ...],
                          construction: str,
                          ) -> UDE:
    """Bypasses UDE.__init__ (needs hydra configs unrelated to solve()), setting
    only the fields solve()/vector_field() actually read. z0_free is passed straight
    through an identity constraint -- z0 construction has its own tests elsewhere,
    this one isolates solver + vector-field finiteness.

    Returns:
        ude - bare UDE that solve() and vector_field() run on

    Args:
        prior - compartment model the networks correct
        z0 - initial state, shape (D,)
        active_idx - corrected indices, one constant network each
        construction - name of the UDE construction, e.g. "process_perturbative"
    """
    active_alpha = tuple(0.3 for _ in active_idx)
    nn_raw = tuple(_ConstantNN(jnp.asarray(0.4)) for _ in active_idx)
    interaction_level, interaction_type = CONSTRUCTIONS[construction]
    if interaction_level == "parameter":
        links = parameter_links(construction, prior, active_idx)
    else:
        links = tuple(LINKS[construction] for _ in active_idx)

    ude = object.__new__(UDE)  # skips the Hydra config steps which use __init__
    for name, val in [
        ("prior", prior),
        ("nn_raw", nn_raw),
        ("interaction_level", interaction_level),
        ("interaction_type", interaction_type),
        ("links", links),
        ("nn_inputs", (("t", "raw"), *((name, "raw") for name in prior.state_names))),
        ("N_people", None),
        ("active_idx", active_idx),
        ("active_alpha", active_alpha),
        ("autonomous", False),
        ("N", 1.0),
        ("t_scale", 1.0),
        ("target_scaler", IdentityScaler()),
        ("default_args", None),
        ("dt0", 0.1),
        ("max_steps", 100_000),
        ("solver", dfx.Tsit5()),
        ("step_control", dfx.PIDController(rtol=1e-3, atol=1e-6)),
        ("constraints_fn", lambda free, N, scaler: free),
        ("z0_free", jnp.asarray(z0, dtype=jnp.float32)),
        ("z0_params", None),
        ("noise", None),
        ("periods", None),
    ]:
        object.__setattr__(ude, name, val)
    return ude


def _make_sir_ude(active_idx, construction):
    prior, z0 = _make_sir()
    return _make_solve_ready_ude(prior, z0, active_idx, construction)


def _make_seir_ude(active_idx, construction):
    prior, z0 = _make_seir()
    return _make_solve_ready_ude(prior, z0, active_idx, construction)


def _make_pure_ode_case(make_prior):
    """No active NN correction -- exercises solve()/vector_field() with the
    prior alone, same as a 'pure_prior' architecture config."""
    prior, z0 = make_prior()
    return _make_solve_ready_ude(prior, z0, (), "none")

# we have 10 ODEs, we want to check now for each does solving them give finite
# number
# we have a list and loop through them ( "si" , _make_si ) ( "sir", _make_sir) etc
# then we add a list of sir and Seir udes manually
SOLVE_CASES = [
    (f"{name}_pure_ode", lambda mp=make_prior: _make_pure_ode_case(mp))
    for name, make_prior in PRIOR_CASES
] + [
    ("sir_ude_deriv_active",      lambda: _make_sir_ude((0,), "derivative_additive")),
    ("seir_ude_parameter_active", lambda: _make_seir_ude((0, 1), "parameter_perturbative")),
]


@pytest.mark.parametrize("name, make_ude", SOLVE_CASES)
def test_full_solve_produces_finite_trajectory(name, make_ude):
    """Integrates the real vector field over a time window and checks every
    saved state is finite -- catches blow-ups a single-timestep derivs() call
    can't, without paying eqx.error_if's per-step host-callback cost."""
    ude = make_ude()
    ts = jnp.linspace(0.0, 50.0, 26)    # days 0, 2, ..., 50
    model_input = make_series_data(ts_raw=ts, y=jnp.zeros_like(ts),
                                   t0_raw=0.0, grid_step=2.0, t_scale=1.0)

    sol = ude.solve(model_input=model_input)

    assert jnp.all(jnp.isfinite(sol.ys)), f"[{name}] non-finite state in trajectory"
