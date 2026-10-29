"""
The two z0 paths inside a built model (BaseODE / UDE), from the real configs.

  old path: init_strategy + z0_constraint      (priors=sir)
  new path: z0 config block                    (priors=sir_z0_new)

Built the way run_forecast.py builds a run: compose the config, load the data, build_model.
Data: sir_synthetic (simbaML SIR, N = 1010, I0 = 10, max scaler), pure SIR ODE predicting I,
so there is no NN and only z0 and the kinetic parameters are in the model.

Tests:
1. the new path starts from the same z0 as the old path, for seeds 0, 1, 2
2. a fixed I0 = 10 people comes back as 10 people (S0 = 1000, R0 = 0) through the max scaler
3. the training loss gradient reaches the trainable I0; the mass-conservation S has no parameters
4. both z0 blocks given raises
5. no z0 block given raises
6. a z0_constraint that doesn't sum to N ('positive') raises in a pure prior model
7. the mass check raises for process and parameter corrections, skips derivative corrections
8. the mass check passes float32 rounding at COVID's N = 8.3e7
"""
from pathlib import Path
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pytest
from hydra import initialize_config_dir, compose

from src.utils.config_resolvers import register_config_resolvers
from src.data import load_preprocess, build_exp_data
from src.models.model_builder import build_model
from src.models.model_utils.initial_integration_condition import check_z0_mass_conservation

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
SIR_SYNTHETIC = ["data=sir_synthetic", "architecture=pure_prior_state"]

# seeds the old and new path are compared on (each seed gives a different random I0)
SEEDS = [0, 1, 2]
# seed for the tests that build one model
SEED = 0

register_config_resolvers()


def build(overrides: list[str], seed: int = SEED):
    """Compose the config with these overrides and build the untrained model and its data."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose("config", overrides=overrides)
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = build_model(cfg, exp_data=exp_data, key=jax.random.PRNGKey(seed), ode_start={})
    return model, exp_data


# ---------------------------------------------------------------------------
# new path reproduces the old one
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_new_path_starts_where_old_path_starts(seed):
    """
    sir_z0_new draws I0 from the same distribution as the old constructor (sir_rand) with the
    same key, so for every seed both models must start from the same z0, in model units
    (max scaler). Catches a wrong key handout, a wrong people -> model units conversion or
    a wrong compartment order.
    """
    old, _ = build(["priors=sir", *SIR_SYNTHETIC], seed)
    new, _ = build(["priors=sir_z0_new", *SIR_SYNTHETIC], seed)
    np.testing.assert_allclose(np.asarray(new.z0), np.asarray(old.z0), rtol=1e-5)


def test_fixed_start_in_people_comes_back_in_people():
    """
    A fixed I0 = 10 people must be I0 = 10 people when z0 is mapped back to data units,
    with S0 = N - 10 and R0 = 0: the max scaler divides on the way in and multiplies back.
    """
    model, exp_data = build(["priors=sir_z0_new", *SIR_SYNTHETIC,
                             "priors.z0.I.random_init=false", "priors.z0.I.value=10"])
    z0_people = np.asarray(exp_data.target_scaler.inverse_transform(model.z0_phys))
    np.testing.assert_allclose(z0_people, [1000.0, 10.0, 0.0], rtol=1e-5)


def test_loss_gradient_reaches_the_new_z0():
    """
    Training must be able to move z0: the gradient of a prediction loss with respect to the
    trainable I0 is finite and non-zero. The mass-conservation entry S has no parameters.
    """
    model, exp_data = build(["priors=sir_z0_new", *SIR_SYNTHETIC])
    data = exp_data.training

    def loss(m):
        return jnp.mean((m(model_input=data) - data.y.squeeze()) ** 2)

    grad = eqx.filter_grad(loss)(model)
    g_I = grad.z0_params["I"].raw
    assert bool(jnp.isfinite(g_I)) and float(g_I) != 0.0
    assert jax.tree_util.tree_leaves(eqx.filter(model.z0_params["S"], eqx.is_array)) == []


# ---------------------------------------------------------------------------
# exactly one z0 path
# ---------------------------------------------------------------------------

def test_both_z0_blocks_raise():
    """seir_initial_integration_cond has both blocks; left in, the model can't tell which to use."""
    with pytest.raises(ValueError, match="not both"):
        build(["priors=seir_initial_integration_cond"])


def test_no_z0_block_raises():
    """The old block set to null and no z0 block: nothing builds z0."""
    with pytest.raises(ValueError, match="no z0"):
        build(["priors=sir", *SIR_SYNTHETIC, "priors.init_strategy=null", "priors.z0_constraint=null"])


# ---------------------------------------------------------------------------
# z0 must sum to N unless the NN corrects the derivatives
# ---------------------------------------------------------------------------

def test_non_conserving_z0_constraint_raises_in_a_conserving_model():
    """
    The 'positive' constraint gives a z0 that doesn't sum to N. With a pure prior
    (interaction_level 'process') the total stays at its start, so the run would model a
    different population: the build must refuse it.
    """
    with pytest.raises(ValueError, match="must sum to N"):
        build(["priors=sir", *SIR_SYNTHETIC, "priors.z0_constraint=positive"])


@pytest.mark.parametrize("level, raises", [("process", True), ("parameter", True), ("deriv", False)])
def test_mass_check_only_skips_derivative_corrections(level, raises):
    """
    z0 = (900, 50, 30) sums to 980, N = 1000. Process and parameter corrections conserve the
    total, so this must raise; a derivative correction doesn't, so it must pass.
    """
    z0 = jnp.array([900.0, 50.0, 30.0])
    if raises:
        with pytest.raises(ValueError):
            check_z0_mass_conservation(z0, 1000.0, level)
    else:
        check_z0_mass_conservation(z0, 1000.0, level)


def test_mass_check_tolerates_float32_rounding():
    """N = 8.3e7 (COVID) in float32: S0 = N - rest is off by a few people; that must pass."""
    N = 83166710.0
    z0 = jnp.array([N - 36.81 - 18.71, 36.81, 18.71, 0.0], dtype=jnp.float32)
    check_z0_mass_conservation(z0, N, "process")
