"""
Tests for nn_input_mode='fourier_time' (Fourier time features, Schmid et al. 2026).

1. Features: the input is [t, sin..., cos...], length 1 + 2K, and each wave
   repeats after its period (given in days, with t in rescaled model time).
2. Resolver: nn_in_size counts 1 + 2K inputs for fourier_time and refuses a
   fourier_time config without periods.
3. Built model: a config with fourier_time builds a UDE whose network accepts
   the input make_nn_input produces (resolver and input length agree).
4. NODE: for each nn_input_mode (and autonomous) the MLP's in_size from the resolver
   equals the length of the input it is given, and the vector field runs.

NOTE: @pytest.mark.parametrize(...) means run the following test once for each entry of (...)
"""
# pylint: disable=invalid-name
import os

import jax
import jax.numpy as jnp
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.data import load_preprocess, build_exp_data
from src.models.model_builder import build_model
from src.models.model_utils.nn_utils import make_nn_input
from src.utils.config_resolvers import register_config_resolvers

# path to the repo's configs/ folder, so Hydra can compose a real config in test 3
CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
# fixed random key: the built model's network weights are the same every run
KEY = jax.random.PRNGKey(0)

# the paper's two periods in days (omega = 7 and 12 at their t_scale of 394 days)
PERIODS = (354.0, 206.0)
# t_scale > 1 so a forgotten t * t_scale would give the wrong period and fail test 1
T_SCALE = 394.0


def _fourier_input(t):
    """make_nn_input in fourier_time mode at model time t; the state z is not used."""
    return make_nn_input(jnp.asarray(t),        # t as the solver passes it: a 0-d array
                         jnp.zeros(2),           # any state; fourier_time ignores z
                         autonomous=False,       # autonomous=True would return z only
                         nn_input_mode="fourier_time",
                         t_scale=T_SCALE,        # days per unit of model time
                         periods=PERIODS)        # periods in days


# --- 1. features -----------------------------------------------------------------

def test_fourier_input_is_t_then_sin_then_cos():
    """
    Order and length the network (and nn_in_size) rely on: [t, sin_1, sin_2, cos_1, cos_2].
    At t = 0 every sin is 0 and every cos is 1.
    """
    x = _fourier_input(0.3)
    # 1 entry for t, then one sin and one cos per period
    assert x.shape == (1 + 2 * len(PERIODS),)
    # t itself comes first, in model time (not multiplied by t_scale)
    assert float(x[0]) == pytest.approx(0.3)

    # at t = 0: t = 0, sin(0) = 0 for both periods, cos(0) = 1 for both periods
    x0 = _fourier_input(0.0)
    assert jnp.allclose(x0, jnp.array([0.0, 0.0, 0.0, 1.0, 1.0]))


# run once per period: k = 0 with 354 days, k = 1 with 206 days
@pytest.mark.parametrize("k, period_days", list(enumerate(PERIODS)))
def test_each_wave_repeats_after_its_period_in_days(k, period_days):
    """
    Periods are in days but t is model time (days = t * t_scale). Moving t by
    one period in model time (period_days / t_scale) must bring that wave's
    sin and cos back to the same values.
    """
    t = 0.3   # any time; 0.3 avoids the special values at t = 0
    x_now = _fourier_input(t)
    # one full period later, written in model time: e.g. 354 days / 394 = 0.898
    x_one_period_later = _fourier_input(t + period_days / T_SCALE)

    # where wave k sits in [t, sin_1, ..., sin_K, cos_1, ..., cos_K]
    sin_k = 1 + k                    # skip the leading t
    cos_k = 1 + len(PERIODS) + k     # skip t and all the sin entries
    # abs=1e-5: float32 rounding; a wrong period would be off by far more
    assert float(x_one_period_later[sin_k]) == pytest.approx(float(x_now[sin_k]), abs=1e-5)
    assert float(x_one_period_later[cos_k]) == pytest.approx(float(x_now[cos_k]), abs=1e-5)


# --- 2. resolver -----------------------------------------------------------------

# the same in_size line as the architecture configs, on a minimal config.
# oc.select(value, default fallback): periods, or None when the key is missing
IN_SIZE = ("${nn_in_size:${model.autonomous},${model.nn_input_mode},${latent_dim},"
           "${oc.select:model.periods,null}}")


def _in_size(model_cfg):
    """Resolve IN_SIZE for a small hand-made config (latent_dim = 2) and return the number."""
    register_config_resolvers()   # makes ${nn_in_size:...} known to OmegaConf
    cfg = OmegaConf.create({"latent_dim": 2, "model": model_cfg, "in_size": IN_SIZE})
    return cfg.in_size            # reading it runs the resolver


def test_resolver_counts_t_plus_sin_and_cos_per_period():
    """Two periods: t + 2 sin + 2 cos = 5 inputs."""
    model_cfg = {"autonomous": False, "nn_input_mode": "fourier_time", "periods": list(PERIODS)}
    assert _in_size(model_cfg) == 5


def test_resolver_refuses_fourier_time_without_periods():
    """
    A fourier_time config with no periods key must fail when composed,
    not train with a wrong in_size.
    """
    # no "periods" key: oc.select hands the resolver None
    model_cfg = {"autonomous": False, "nn_input_mode": "fourier_time"}
    # OmegaConf wraps the resolver's ValueError, so match on our message, not the type
    with pytest.raises(Exception, match="needs architecture.model.periods"):
        _in_size(model_cfg)


# --- 3. built model --------------------------------------------------------------

def test_fourier_time_model_builds_and_its_network_runs():
    """
    Built from a real architecture config, as main.py builds it. The MLP's
    in_size comes from the resolver and the input from make_nn_input; if the two
    disagree, the network's first layer fails on the matrix shapes.
    """
    register_config_resolvers()
    # compose the full config with the same overrides a user would type on the command line
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=process_perturbative", "priors=sir", "data=early_covid_no_scaling",
            "architecture.model.nn_input_mode=fourier_time",
            # "+" because periods is not a key in the architecture config
            f"+architecture.model.periods={list(PERIODS)}",
        ])
    # load the data and build the model exactly as main.py does
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = instantiate(cfg.architecture.model, _partial_=True)(
        key=KEY,
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )

    # periods stay in days on the model; the conversion happens inside the features
    assert model.periods == PERIODS

    z = jnp.ones(cfg.priors.latent_dim)   # any state; values don't matter here
    # the input the network sees has exactly as many entries as the MLP expects
    x = model.nn_input(jnp.asarray(0.5), z)
    assert x.shape == (model.nn_raw[0].in_size,)

    # run every correction network once; a shape mismatch would raise here
    outputs = model._nn_outputs(jnp.asarray(0.5), z)   # pylint: disable=protected-access
    assert all(jnp.isfinite(u) for u in outputs)


# --- 4. NODE ---------------------------------------------------------------------

# (overrides, expected input length): one state x, so full_state is [t, x] and autonomous is [x]
NODE_MODES = [
    (["architecture.model.nn_input_mode=time"],                   1),
    (["architecture.model.nn_input_mode=full_state"],             2),
    (["architecture.model.nn_input_mode=normalized_state"],       2),
    (["architecture.model.nn_input_mode=fourier_time",
      f"+architecture.model.periods={list(PERIODS)}"],           1 + 2 * len(PERIODS)),
    (["architecture.model.autonomous=true"],                      1),
]

@pytest.mark.parametrize("overrides, length", NODE_MODES,
                         ids=["time", "full_state", "normalized_state", "fourier_time", "autonomous"])
def test_node_input_matches_its_in_size(overrides, length):
    """
    The MLP's in_size comes from the nn_in_size resolver and its input from make_nn_input
    (MlpNode.nn_input); if the two disagree, the first layer fails on the matrix shapes.
    """
    register_config_resolvers()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=mlp", "data=covid_counts_max", *overrides])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = build_model(cfg, exp_data=exp_data, key=KEY)

    z = model.z0
    x = model.nn_input(jnp.asarray(0.5), z)
    assert x.shape == (length,) == (model.nn.in_size,)
    # one derivative per state, finite
    dzdt = model.vector_field(jnp.asarray(0.5), z)
    assert dzdt.shape == z.shape and bool(jnp.all(jnp.isfinite(dzdt)))
