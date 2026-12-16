"""
Tests for per-group optimizers (src/training/optimizers.py, issue #84).

Tests:
    test_labels_new_z0_path                 - UDE with a z0 block: prior -> kinetic, z0_params ->
                                              initial_values, network -> default
    test_labels_old_z0_path_and_mlp         - z0_free -> initial_values; MLP baseline: z0_params['x'] ->
                                              initial_values, nn and readout -> default
    test_no_param_groups_is_one_optimizer   - without param_groups: exactly the old optimizer
    test_group_learning_rates               - Adam's first step is lr * sign(grad), per group
    test_unlisted_group_uses_default        - a group missing from param_groups gets the default
    test_full_override_with_target          - a group block with _target_ replaces the optimizer
    test_unknown_group_raises
    test_schedule_interpolation_resolves    - ${training.num_epochs} inside a schedule still works
    test_pipeline_with_param_groups         - full run with param_groups (integration)
"""
import os
import subprocess
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.models.model_builder import build_model
from src.training.optimizers import build_optimizer, param_group_labels

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO_ROOT / "configs")
KEY = jax.random.PRNGKey(0)


def _compose(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def _model(overrides):
    """
    Returns:
        cfg, params - the composed config and the model's trainable arrays
    """
    cfg = _compose(overrides)
    model = build_model(cfg, exp_data=build_exp_data(cfg, load_preprocess(cfg.data)), key=KEY)
    return cfg, eqx.filter(model, eqx.is_array)


def _labels_by_path(params) -> dict[str, str]:
    labels = param_group_labels(params)
    return {jax.tree_util.keystr(p): l for p, l in jax.tree_util.tree_leaves_with_path(labels)}


def _first_step(cfg, params, groups=None):
    """
    One optimizer step with every gradient = 1.

    Returns:
        updates - path -> update array
    """
    train_cfg = cfg.training.copy()
    if groups is not None:
        OmegaConf.set_struct(train_cfg, False)
        train_cfg.param_groups = groups
    opt = build_optimizer(train_cfg)
    grads = jax.tree.map(jnp.ones_like, params)
    updates, _ = opt.update(grads, opt.init(params), params)
    return {jax.tree_util.keystr(p): np.asarray(u) for p, u in jax.tree_util.tree_leaves_with_path(updates)}


UDE_Z0_BLOCK = ["architecture=parameter_additive", "priors=seir_literature_z0", "data=covid_counts_max"]


def test_labels_new_z0_path():
    _, params = _model(UDE_Z0_BLOCK)
    labels = _labels_by_path(params)
    for path, label in labels.items():
        if path.startswith(".prior"):
            assert label == "kinetic", path
        elif path.startswith(".z0_params"):
            assert label == "initial_values", path
        else:
            assert path.startswith(".nn_raw") and label == "default", path
    assert {".prior.beta.raw", ".z0_params['E'].raw", ".z0_params['I'].raw"} <= set(labels)


def test_labels_old_z0_path_and_mlp():
    _, params = _model(["architecture=process_perturbative", "priors=sir", "data=early_covid_no_scaling"])
    labels = _labels_by_path(params)
    assert labels[".z0_free"] == "initial_values"
    assert labels[".prior.beta.raw"] == "kinetic"

    # the MLP builds its z0 from the z0 block of mlp.yaml: one trainable entry x
    _, params = _model(["architecture=mlp", "priors=sir", "data=early_covid_no_scaling"])
    labels = _labels_by_path(params)
    assert labels[".z0_params['x'].raw"] == "initial_values"
    assert all(l == "default" for p, l in labels.items() if p != ".z0_params['x'].raw")


def test_no_param_groups_is_one_optimizer():
    """
    Without param_groups the result is exactly the configured optimizer: same updates.
    """
    cfg, params = _model(UDE_Z0_BLOCK)
    assert OmegaConf.select(cfg, "training.param_groups", default=None) is None
    plain = hydra.utils.instantiate(cfg.training.optimizer)
    grads = jax.tree.map(jnp.ones_like, params)
    expected, _ = plain.update(grads, plain.init(params), params)
    got = _first_step(cfg, params)
    for path, u in jax.tree_util.tree_leaves_with_path(expected):
        np.testing.assert_allclose(got[jax.tree_util.keystr(path)], np.asarray(u), rtol=1e-6)


def test_group_learning_rates():
    """
    Adam's first update is -lr * sign(grad) (up to eps): each group moves by its own lr.
    """
    cfg, params = _model(UDE_Z0_BLOCK)
    lr_default = float(cfg.training.optimizer.learning_rate.init_value)
    groups = {"kinetic": {"learning_rate": {"init_value": 0.1}},
              "initial_values": {"learning_rate": {"init_value": 0.05}}}
    updates = _first_step(cfg, params, groups)
    for path, u in updates.items():
        lr = 0.1 if path.startswith(".prior") else 0.05 if path.startswith(".z0_params") else lr_default
        np.testing.assert_allclose(np.abs(u), lr, rtol=1e-4, err_msg=path)


def test_unlisted_group_uses_default():
    cfg, params = _model(UDE_Z0_BLOCK)
    lr_default = float(cfg.training.optimizer.learning_rate.init_value)
    updates = _first_step(cfg, params, {"kinetic": {"learning_rate": {"init_value": 0.1}}})
    for path, u in updates.items():
        if path.startswith(".z0_params"):
            np.testing.assert_allclose(np.abs(u), lr_default, rtol=1e-4)


def test_full_override_with_target():
    """
    A block with its own _target_ is used as is (here plain SGD, update = -lr * grad).
    """
    cfg, params = _model(UDE_Z0_BLOCK)
    updates = _first_step(cfg, params, {"kinetic": {"_target_": "optax.sgd", "learning_rate": 0.3}})
    for path, u in updates.items():
        if path.startswith(".prior"):
            np.testing.assert_allclose(u, -0.3, rtol=1e-6)


def test_unknown_group_raises():
    cfg, params = _model(UDE_Z0_BLOCK)
    with pytest.raises(ValueError, match="unknown group"):
        _first_step(cfg, params, {"network": {"learning_rate": {"init_value": 0.1}}})


def test_schedule_interpolation_resolves():
    """
    minimal_debug's schedule uses decay_steps: ${training.num_epochs}; param_groups must resolve it.
    """
    cfg, params = _model([*UDE_Z0_BLOCK, "training=minimal_debug"])
    updates = _first_step(cfg, params, {"kinetic": {"learning_rate": {"init_value": 0.1}}})
    assert all(np.all(np.isfinite(u)) for u in updates.values())


@pytest.mark.integration
def test_pipeline_with_param_groups(tmp_path):
    run_dir = tmp_path / "PARAM_GROUPS"
    cmd = [
        "uv", "run", "python", "main.py",
        "presets=basic_run", *UDE_Z0_BLOCK,
        "+training.param_groups.kinetic.learning_rate.init_value=0.05",
        "+training.param_groups.initial_values.learning_rate.init_value=0.05",
        "hydra.mode=RUN", f"hydra.run.dir={run_dir}",
        "training.num_epochs=10", "training.print_every=999999",
        "experiments.wandb.enabled=false", "experiments.mlflow.enabled=false",
        "experiments.plotting.master_panel=false", "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "Optimizer per parameter group" in result.stdout
    assert "✓ Run finished" in result.stdout
