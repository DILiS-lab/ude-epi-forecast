"""
One compiled program for every start of a multistart.

eqx.filter_jit caches a compiled program by the static part of its arguments: the treedef and
every non-array leaf, compared with ==. If anything static differs between starts (a start
value, a closure, a scaler or loss compared by identity, a new optimizer object), every start
traces and compiles its training again. These tests pin the pieces that used to differ.

    test_trainable_kinetic_parameters_share_their_static_part     - start lives in raw
    test_fixed_kinetic_parameter_keeps_its_value
    test_trainable_initial_conditions_share_their_static_part
    test_links_compare_by_value / test_link_formulas_unchanged    - frozen dataclasses, not closures
    test_scalers_compare_by_value
    test_combined_loss_compares_by_value
    test_optimizer_cache                                          - same config, same object
    test_two_starts_have_equal_static_parts                       - whole models from build_model
    test_second_start_does_not_compile                            - counted with jax.monitoring
    test_second_lstm_seed_does_not_compile                        - the LSTM baseline, two seeds
"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.data.data_scalings import MaxScaler, MinMaxScaler, StandardScaler
from src.models.model_builder import build_model
from src.models.model_utils.initial_integration_condition import IntegrationInitialCondition
from src.models.model_utils.ude_consistency import (
    logit_link, softplus_inv, two_sided_softplus_link)
from src.priors.kinetic_params import KineticParameter
from src.training.loss_functions import CombinedLoss
from src.training.optimizers import build_optimizer
from src.training.train_orchestrator import train_orchestrator

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def _static(tree):
    """The part of a pytree filter_jit compiles against: treedef and non-array leaves."""
    static = eqx.partition(tree, eqx.is_array)[1]
    return jax.tree.structure(static), jax.tree.leaves(static)


# --------------------------------------------------------------------------
# start values live in arrays, not in static fields
# --------------------------------------------------------------------------

def test_trainable_kinetic_parameters_share_their_static_part():
    a = KineticParameter(lower=0.01, upper=5.0, value=0.3, trainable=True, key=jax.random.PRNGKey(0))
    b = KineticParameter(lower=0.01, upper=5.0, value=1.7, trainable=True, key=jax.random.PRNGKey(1))
    assert _static(a) == _static(b)
    assert a.fixed_value is None
    np.testing.assert_allclose(float(a.value), 0.3, rtol=1e-6)   # the start lives in raw
    np.testing.assert_allclose(float(b.value), 1.7, rtol=1e-6)


def test_fixed_kinetic_parameter_keeps_its_value():
    p = KineticParameter(lower=0.01, upper=5.0, value=0.3, trainable=False, key=jax.random.PRNGKey(0))
    assert p.fixed_value == 0.3
    assert float(p.value) == np.float32(0.3)


def test_trainable_initial_conditions_share_their_static_part():
    a = IntegrationInitialCondition(value=10.0, lower=1.0, upper=100.0, trainable=True,
                                    key=jax.random.PRNGKey(0))
    b = IntegrationInitialCondition(value=40.0, lower=1.0, upper=100.0, trainable=True,
                                    key=jax.random.PRNGKey(1))
    assert _static(a) == _static(b)
    np.testing.assert_allclose(float(a.value), 10.0, rtol=1e-6)
    np.testing.assert_allclose(float(b.value), 40.0, rtol=1e-6)


# --------------------------------------------------------------------------
# links: frozen dataclasses instead of closures
# --------------------------------------------------------------------------

def _old_logit_link(lower, upper):
    """logit_link as it was (closures), reference only."""
    width = upper - lower
    return (lambda x: lower + width * jax.nn.sigmoid(x),
            lambda p: jnp.log(p - lower) - jnp.log(upper - p))


def _old_two_sided_softplus_link(lower, upper):
    """two_sided_softplus_link as it was (closures), reference only."""
    width = upper - lower

    def link_inv(p):
        s = p - lower
        return softplus_inv(s) - jnp.log(-jnp.expm1(s - width))
    return lambda x: lower + jax.nn.softplus(x) - jax.nn.softplus(x - width), link_inv


@pytest.mark.parametrize("build", [logit_link, two_sided_softplus_link])
def test_links_compare_by_value(build):
    assert build(0.1, 2.0) == build(0.1, 2.0)
    assert hash(build(0.1, 2.0)) == hash(build(0.1, 2.0))
    assert build(0.1, 2.0) != build(0.1, 3.0)
    assert logit_link(0.1, 2.0) != two_sided_softplus_link(0.1, 2.0)


@pytest.mark.parametrize("build, old", [(logit_link, _old_logit_link),
                                        (two_sided_softplus_link, _old_two_sided_softplus_link)])
def test_link_formulas_unchanged(build, old):
    x = jnp.linspace(-4.0, 4.0, 17)
    p = jnp.linspace(0.15, 1.95, 17)
    (link, inv), (old_link, old_inv) = build(0.1, 2.0), old(0.1, 2.0)
    assert jnp.array_equal(link(x), old_link(x))
    assert jnp.array_equal(inv(p), old_inv(p))
    # and under jit, where they are traced
    assert jnp.array_equal(jax.jit(link)(x), jax.jit(old_link)(x))


# --------------------------------------------------------------------------
# scalers, losses, optimizers
# --------------------------------------------------------------------------

def test_scalers_compare_by_value():
    data = np.array([1.0, 3.0, 7.0], dtype=np.float32)   # a 1-D series, as the pipeline fits
    for cls in (MaxScaler, MinMaxScaler, StandardScaler):
        a, b = cls.fit(data), cls.fit(data.copy())
        assert a is not b
        assert a == b and hash(a) == hash(b)
    assert MaxScaler.fit(data) != MaxScaler.fit(2 * data)
    assert MaxScaler.fit(data) != MinMaxScaler.fit(data)


def test_combined_loss_compares_by_value():
    terms = [{"fn": "obs_nll", "weight": 1.0}, {"fn": "compartment_simplex", "weight": 0.01}]
    assert CombinedLoss(terms) == CombinedLoss([dict(t) for t in terms])
    assert hash(CombinedLoss(terms)) == hash(CombinedLoss(terms))
    assert CombinedLoss(terms) != CombinedLoss([terms[0], {**terms[1], "weight": 0.1}])


def test_optimizer_cache():
    def cfg(lr):
        return OmegaConf.create({"num_epochs": 100, "optimizer": {
            "_target_": "optax.adam", "learning_rate": lr}})
    assert build_optimizer(cfg(1e-3)) is build_optimizer(cfg(1e-3))
    assert build_optimizer(cfg(1e-3)) is not build_optimizer(cfg(1e-2))
    # interpolations are resolved before the comparison
    a = OmegaConf.create({"num_epochs": 100, "optimizer": {
        "_target_": "optax.adam", "learning_rate": 1e-3, "b1": "${num_epochs}"}})
    b = OmegaConf.create({"num_epochs": 200, "optimizer": {
        "_target_": "optax.adam", "learning_rate": 1e-3, "b1": "${num_epochs}"}})
    assert build_optimizer(a) is not build_optimizer(b)


# --------------------------------------------------------------------------
# whole models of two starts
# --------------------------------------------------------------------------

# SEIR UDE with trainable beta/gamma/sigma and trainable E0, I0 (z0 block), with a
# warm-up and an observation model, as warmup_covid; the start is set per "row" below
OVERRIDES = ["presets=warmup_covid", "priors.z0.E.random_init=false",
             "priors.z0.I.random_init=false", "training.num_epochs=4",
             "training.warmup.epochs=2", "training.print_every=0"]
STARTS = [  # (key, kinetic_start, z0_start), as two rows of a multistart table give them
    (0, {"beta": 0.3, "gamma": 0.2, "sigma": 0.25}, {"E": 20.0, "I": 30.0}),
    (1, {"beta": 0.7, "gamma": 0.4, "sigma": 0.5}, {"E": 50.0, "I": 12.0}),
]


@pytest.fixture(scope="module")
def setup():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=OVERRIDES)
    return cfg


def _model(cfg, seed, kinetic_start, z0_start):
    # each run fits its own scaler and builds its own model, as main.run_experiment does
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    model = build_model(cfg, exp_data=exp_data, key=jax.random.PRNGKey(seed),
                        kinetic_start=kinetic_start, z0_start=z0_start)
    return model, exp_data


def test_two_starts_have_equal_static_parts(setup):
    (m0, _), (m1, _) = (_model(setup, *s) for s in STARTS)
    assert _static(m0) == _static(m1)
    # and they really are different starts
    assert float(m0.prior.beta()) != float(m1.prior.beta())


def test_second_start_does_not_compile(setup):
    """Train two starts in one process: the second compiles no training program."""
    compiled = []

    def listener(event, duration, **kw):
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(str(kw.get("fun_name", "")))

    runs = [_model(setup, *s) for s in STARTS]
    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        for i, (model, exp_data) in enumerate(runs):
            compiled.append(f"--- start {i}")
            train_orchestrator(cfg=setup, model_input=exp_data.training, model=model)
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)

    second = compiled[compiled.index("--- start 1") + 1:]
    assert not [name for name in second if "train_epochs" in name], second


def test_second_lstm_seed_does_not_compile():
    """The LSTM baseline: two seeds (multistart_seeds rows) share one compiled training program."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "architecture=lstm", "noise=log_normal", "training.loss=obs_nll",
            "training.num_epochs=4", "training.print_every=0"])
    runs = []
    for seed in (0, 1):
        exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
        runs.append((build_model(cfg, exp_data=exp_data, key=jax.random.PRNGKey(seed)), exp_data))
    assert _static(runs[0][0]) == _static(runs[1][0])

    compiled = []

    def listener(event, duration, **kw):
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(str(kw.get("fun_name", "")))

    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        for i, (model, exp_data) in enumerate(runs):
            compiled.append(f"--- start {i}")
            model.train(cfg, exp_data)
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)

    second = compiled[compiled.index("--- start 1") + 1:]
    assert any("train_epochs" in name for name in compiled[:compiled.index("--- start 1")])
    assert not [name for name in second if "train_epochs" in name], second
