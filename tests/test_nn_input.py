"""
Tests for nn_input_mode with t: fourier (Fourier time features, Schmid et al. 2026),
and for parse_nn_input_mode, which checks the nn_input_mode dict and puts it in order.

1. Features: the input is [t, sin..., cos...], length 1 + 2K, and each wave
   repeats after its period (given in days, with t in rescaled model time).
2. Resolver: nn_in_size counts 1 + 2K inputs for t: fourier, plus one per listed
   compartment, and refuses a t: fourier config without periods.
3. Built model: a config with t: fourier builds a UDE whose network accepts
   the input make_nn_input produces (resolver and input length agree).
4. Parser: the pairs come out as t first, then in state_names order; what is not
   listed is left out; every mistake in the config raises instead of being skipped.
5. Options: raw, log and normalized give the numbers worked out by hand; log is 0 with a
   finite gradient at 0 people and below, and refuses data that are not in people.
6. Built model with log: the config's dict reaches the network, with N in people taken
   from the data.
7. NODE: the same dict decides what its MLP sees; its state z only takes raw.

NOTE: @pytest.mark.parametrize(...) means run the following test once for each entry of (...)
"""
# pylint: disable=invalid-name
import os
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.data import load_preprocess, build_exp_data
from src.data.data_scalings import DataScaler, IdentityScaler, MaxScaler, StandardScaler
from src.data.data_structures import ExpData
from src.models.model_utils.model_diagnostics import _nn_input_names
from src.models.model_utils.nn_utils import (make_nn_input, parse_nn_input_mode,
                                             population_for_log)
from src.models.mlp import MlpNode
from src.models.ude import UDE
from src.utils.config_resolvers import register_config_resolvers

# path to the repo's configs/ folder, so Hydra can compose a real config in test 3
CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
# fixed random key: the built model's network weights are the same every run
KEY = jax.random.PRNGKey(0)

# the paper's two periods in days (omega = 7 and 12 at their t_scale of 394 days)
PERIODS = (354.0, 206.0)
# t_scale > 1 so a forgotten t * t_scale would give the wrong period and fail test 1
T_SCALE = 394.0


def _fourier_input(t: float) -> jax.Array:
    """
    make_nn_input with t: fourier at model time t; the state z is not used.

    Returns:
        nn_input - [t, sin..., cos...], length 1 + 2 * len(PERIODS)

    Args:
        t - model time (days / T_SCALE)
    """
    return make_nn_input(jnp.asarray(t),        # t as the solver passes it: a 0-d array
                         jnp.zeros(2),           # any state; no compartment is listed
                         nn_inputs=(("t", "fourier"),),
                         state_names=("S", "I"),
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
    model_cfg = {"autonomous": False, "nn_input_mode": {"t": "fourier"}, "periods": list(PERIODS)}
    assert _in_size(model_cfg) == 5


def test_resolver_counts_compartments_next_to_fourier_time():
    """
    Fourier time and compartments in one dict: 5 for t (as above) + 1 for S + 1 for I = 7.
    Only listed compartments count, so latent_dim (2 in _in_size) plays no role.
    """
    model_cfg = {"autonomous": False, "periods": list(PERIODS),
                 "nn_input_mode": {"t": "fourier", "S": "raw", "I": "log"}}
    assert _in_size(model_cfg) == 7


def test_resolver_refuses_fourier_without_periods():
    """
    A t: fourier config with no periods key must fail when composed,
    not train with a wrong in_size.
    """
    # no "periods" key: oc.select hands the resolver None
    model_cfg = {"autonomous": False, "nn_input_mode": {"t": "fourier"}}
    # OmegaConf wraps the resolver's ValueError, so match on our message, not the type
    with pytest.raises(Exception, match="needs architecture.model.periods"):
        _in_size(model_cfg)


# --- 3. built model --------------------------------------------------------------

def _build_sir_ude(overrides: list[str]) -> tuple[UDE, ExpData, DictConfig]:
    """
    Build a process_perturbative SIR UDE as main.py does; returns (model, exp_data, cfg).

    Returns:
        model - the untrained UDE
        exp_data - the data it was built on
        cfg - the composed config

    Args:
        overrides - Hydra overrides on top of the architecture and prior, e.g. ["data=..."]
    """
    register_config_resolvers()
    # compose the full config with the same overrides a user would type on the command line
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=process_perturbative", "priors=sir", *overrides])
    # load the data and build the model exactly as main.py does
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = instantiate(cfg.architecture.model, _partial_=True)(
        key=KEY,
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )
    return model, exp_data, cfg


def test_fourier_time_model_builds_and_its_network_runs():
    """
    Built from a real architecture config, as main.py builds it. The MLP's
    in_size comes from the resolver and the input from make_nn_input; if the two
    disagree, the network's first layer fails on the matrix shapes.
    """
    model, _, cfg = _build_sir_ude([
        "data=early_covid_no_scaling",
        "architecture.model.nn_input_mode.t=fourier",
        # "+" because periods is not a key in the architecture config
        f"+architecture.model.periods={list(PERIODS)}",
    ])

    # periods stay in days on the model; the conversion happens inside the features
    assert model.periods == PERIODS

    z = jnp.ones(cfg.priors.latent_dim)   # any state; values don't matter here
    # the input the network sees has exactly as many entries as the MLP expects
    x = model.nn_input(jnp.asarray(0.5), z)
    assert x.shape == (model.nn_raw[0].in_size,)

    # run every correction network once; a shape mismatch would raise here
    outputs = model._nn_outputs(jnp.asarray(0.5), z)   # pylint: disable=protected-access
    assert all(jnp.isfinite(u) for u in outputs)


# --- 4. parser -------------------------------------------------------------------

SEIR = ("S", "E", "I", "R")   # the order of z for this prior


# a plain dict, and the DictConfig that Hydra passes on a real run (not a dict subclass)
@pytest.mark.parametrize("make_config", [dict, OmegaConf.create])
def test_parser_orders_by_state_names_and_leaves_out_unlisted(make_config: Callable):
    """
    The network input must not depend on the order the user typed: t first, then
    state_names. E is not listed, so the network does not see it.
    """
    config = make_config({"R": "normalized", "I": "log", "t": "raw", "S": "raw"})
    assert parse_nn_input_mode(config, SEIR) == (
        ("t", "raw"), ("S", "raw"), ("I", "log"), ("R", "normalized"))


def test_parser_leaves_out_t_if_not_listed():
    """t gets no special treatment: a network without time is a dict without t."""
    assert parse_nn_input_mode({"I": "raw"}, SEIR) == (("I", "raw"),)


# each entry: the mistake, and the part of the message that tells the user what is wrong
@pytest.mark.parametrize("config, message", [
    ({"t": "raw", "I": None},   "option=None, name=I"),     # blank in yaml, "I:"
    ({"t": "raw", "I": "logg"}, "option=logg, name=I"),     # typo
    ({"t": "log"},              "option=log, name=t"),      # an option only compartments have
    ({"I": "fourier"},          "option=fourier, name=I"),  # an option only t has
    ({"t": "raw", "A": "raw"},  r"unknown key .*\['A'\]"),  # no A in SEIR
    ({},                        "no nn_input given"),
    ("time",                    "must be a dict"),          # the old way to write it
])
def test_parser_refuses_a_wrong_config(config: dict | str, message: str):
    """A mistake stops the run, it is never skipped (the network would silently miss an input)."""
    with pytest.raises(ValueError, match=message):
        parse_nn_input_mode(config, SEIR)


# --- 5. options ------------------------------------------------------------------

# Easy numbers: 999 people, data divided by a maximum of 100 (max scaling), so N = 9.99.
# log(1 + 999) = log(1000), and 9 people give log(10) / log(1000) = 1/3.
N_PEOPLE = 999.0
MAX_VAL = 100.0


def _log_input(i_scaled: jax.Array | float) -> jax.Array:
    """
    The network input for I: log at a value of I in model units (a scalar).

    Returns:
        x - log(1 + people) / log(1 + N_PEOPLE), a scalar

    Args:
        i_scaled - I in model units, people / MAX_VAL
    """
    z = jnp.array([0.0, 0.0, i_scaled, 0.0])
    return make_nn_input(jnp.asarray(0.0), z, nn_inputs=(("I", "log"),), state_names=SEIR,
                         N=N_PEOPLE / MAX_VAL, N_people=N_PEOPLE)[0]


def test_each_option_gives_the_number_worked_out_by_hand():
    """
    z is in max-scaled units, as during training. raw passes it on unchanged, log first
    converts to people, normalized is the fraction of the population. E is not listed.
    """
    people = jnp.array([800.0, 91.1, 9.0, 99.9])   # S, E, I, R; sum = 1000 = N up to rounding
    x = make_nn_input(jnp.asarray(0.5), people / MAX_VAL,
                      nn_inputs=(("t", "raw"), ("S", "raw"), ("I", "log"), ("R", "normalized")),
                      state_names=SEIR, N=N_PEOPLE / MAX_VAL, N_people=N_PEOPLE)
    #          t    S = 800/100   I = 1/3 (see above)   R = 99.9/999
    expected = [0.5, 8.0,         1.0 / 3.0,            0.1]
    assert x.tolist() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("people", [0.0, -5.0])
def test_log_at_zero_or_below_is_zero_with_finite_gradient(people: float):
    """
    log(0) is -inf, and the solver can step slightly below 0 people. Both must reach
    the network as 0, and the gradient must be finite or training stops with NaN.
    """
    value, grad = jax.value_and_grad(_log_input)(people / MAX_VAL)
    assert float(value) == 0.0
    assert jnp.isfinite(grad)


@pytest.mark.parametrize("scaler, N, message", [
    # an offset: model units / N is not the fraction of the population
    (StandardScaler(mean=np.array(50.0), std=np.array(10.0)), 94.9, "identity or max scaler"),
    # fractions: the whole population is 1.0, so "1 person" means nothing
    (IdentityScaler(), 1.0, "needs data in people"),
])
def test_population_for_log_refuses_data_not_in_people(scaler: DataScaler, N: float, message: str):
    """log counts people, so it raises where the model units can't be turned into people."""
    with pytest.raises(ValueError, match=message):
        population_for_log(scaler, N)


# --- 6. built model with log -----------------------------------------------------

def test_model_with_mixed_options_builds_and_has_finite_gradients():
    """
    The whole path, from the config to the gradient: 33 infected people of 83 million must
    reach the network as log(34) / log(83166711) = 0.193, although the data are max-scaled.
    That only works if the model took N in people from its scaler.
    """
    model, exp_data, _ = _build_sir_ude([
        "data=covid_counts_max",
        "++architecture.model.nn_input_mode={R: normalized, I: log, S: raw}",   # t: raw stays
    ])
    scaler = exp_data.target_scaler
    assert isinstance(scaler, MaxScaler)   # otherwise people and model units are the same

    z = scaler.transform(np.array([83_000_000.0, 33.0, 166_677.0]))   # S, I, R in people
    x = model.nn_input(jnp.asarray(0.5), z)
    expected = [0.5, float(z[0]), 0.193, 166_677.0 / 83_166_710.0]    # t, S, log I, R/N
    assert x.tolist() == pytest.approx(expected, rel=5e-3)
    assert x.shape == (model.nn_raw[0].in_size,)   # the resolver counted the same inputs
    # the sensitivity plot labels them in the same order
    assert _nn_input_names(model) == ["t", "S", "log I", "R/N"]

    # one solve and one backward pass through it, as in a training step
    def total(m: UDE) -> jax.Array:
        """
        One number to differentiate.

        Returns:
            total - sum of the predictions over the training days

        Args:
            m - the UDE
        """
        return jnp.sum(m(model_input=exp_data.training))
    value, grads = eqx.filter_value_and_grad(total)(model)
    assert jnp.isfinite(value)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads))


# --- 7. NODE ---------------------------------------------------------------------

def _build_node(*overrides: str) -> MlpNode:
    """
    Build a NODE from the real mlp config, as main.py does.

    Returns:
        model - the untrained NODE

    Args:
        overrides - Hydra overrides on top of architecture=mlp
    """
    register_config_resolvers()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=mlp", "data=early_covid_no_scaling", *overrides])
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return instantiate(cfg.architecture.model, _partial_=True)(
        key=KEY,
        model_input=exp_data.training,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )


@pytest.mark.parametrize("overrides, sees", [
    ([],                                         [0.5, 2.0]),   # the default: [t, z]
    (["~architecture.model.nn_input_mode.t"],    [2.0]),        # z only
    (["~architecture.model.nn_input_mode.z"],    [0.5]),        # t only
])
def test_node_sees_what_the_dict_lists(overrides: list[str], sees: list[float]):
    """
    dz/dt must be the MLP applied to exactly the listed inputs, here at t = 0.5 and z = 2.
    in_size comes from the resolver, so a wrong count would fail on the matrix shapes.
    """
    model = _build_node(*overrides)
    dzdt = model.vector_field(jnp.asarray(0.5), jnp.array([2.0]))
    expected = model.alpha_nn * model.t_scale * model.nn(jnp.array(sees))
    assert dzdt.tolist() == pytest.approx(expected.tolist())


@pytest.mark.parametrize("override, message", [
    ("architecture.model.nn_input_mode.z=log", "only takes raw"),            # z can be negative
    ("architecture.model.autonomous=true",     "leave t out of nn_input_mode"),
])
def test_node_refuses_log_and_autonomous(override: str, message: str):
    """z is not a number of people, and the dict is the only switch for t."""
    with pytest.raises(Exception, match=message):   # Hydra wraps the ValueError
        _build_node(override)
