"""
Per-epoch metrics (src/utils/run_logging.py): metric_arrays computes them inside JIT,
metric_columns moves them to the host as history columns.

They replace compute_metrics, which read every value with float(...) on the host each epoch.
The reference below is that function as it was on main (56b72f8), so these tests pin that the
history keeps the same keys and the same values.

    test_same_keys_and_values_as_old_compute_metrics - SIR UDE with a noise model and trainable z0
    test_negative_loss_gives_nan_rmse                - obs_nll can be negative: rmse is nan, as before
    test_block_equals_epochs_one_by_one              - a stacked block gives the per-epoch columns
    test_single_compartment_z0_has_no_index          - one compartment: "model/z0", not "model/z0_0"
"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

# importing main registers the ${...} resolvers the configs use
import main  # noqa: F401
from src.data import build_exp_data, load_preprocess
from src.models.model_builder import build_model
from src.utils import run_logging
import src.utils.printing_reporting as print_rep

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")

# SIR UDE, z0 block with a trainable I0, trainable beta and gamma, Gaussian observation model
OVERRIDES = ["presets=basic_run", "priors=sir_z0_new", "data=sir_synthetic",
             "noise=gaussian", "training.loss=obs_nll"]


def old_compute_metrics(epoch, train_loss, model):
    """compute_metrics as it was before metric_arrays / metric_columns (reference only)."""
    metrics = {
        "train/loss": float(train_loss),
        "train/rmse": float(jnp.sqrt(train_loss)) if float(train_loss) >= 0 else float("nan"),
        "train/epoch": int(epoch),
    }
    init_name, init_obj = print_rep.get_initial_cond(model)
    if init_obj is not None:
        flat = jnp.asarray(init_obj).reshape(-1)
        if flat.size == 1:
            metrics[f"model/{init_name}"] = float(flat[0])
        else:
            for i in range(int(flat.size)):
                metrics[f"model/{init_name}_{i}"] = float(flat[i])
    z0 = print_rep.get_initial_latent_state(model)
    if z0 is not None:
        z0 = jnp.asarray(z0).reshape(-1)
        if z0.size == 1:
            metrics["model/z0"] = float(z0[0])
        else:
            for i in range(int(z0.size)):
                metrics[f"model/z0_{i}"] = float(z0[i])
    if hasattr(model, "prior"):
        for name, value in print_rep.get_kinetic_parameters(model).items():
            if getattr(model.prior, name).trainable:
                metrics[f"model/{name}"] = float(value)
    noise = getattr(model, "noise", None)
    if noise is not None:
        for name, value in noise.scalar_params().items():
            metrics[f"model/noise_{name}"] = float(value)
    return metrics


@pytest.fixture(scope="module")
def model():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=OVERRIDES)
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return build_model(cfg, exp_data=exp_data, key=jax.random.PRNGKey(0))


def new_metrics(model, loss, epoch):
    """One epoch through the new path, the way the runner does it: JIT, then to the host."""
    arrays = eqx.filter_jit(run_logging.metric_arrays)(model, loss)
    return {k: v[0] for k, v in run_logging.metric_columns(arrays, first_epoch=epoch).items()}


def test_same_keys_and_values_as_old_compute_metrics(model):
    # the case the test is for: several compartments, trainable z0, kinetic and noise parameters
    assert model.z0.size > 1
    assert any(getattr(model.prior, n).trainable
               for n in print_rep.get_kinetic_parameter_names(model))
    assert model.noise is not None

    loss = jnp.asarray(0.37, dtype=jnp.float32)
    old = old_compute_metrics(7, loss, model)
    new = new_metrics(model, loss, 7)

    assert set(new) == set(old)
    assert {"model/z0_0", "model/beta", "model/gamma", "model/noise_sigma"} <= set(new)
    for key, value in old.items():
        np.testing.assert_allclose(new[key], value, rtol=1e-6, err_msg=key)


def test_negative_loss_gives_nan_rmse(model):
    new = new_metrics(model, jnp.asarray(-1.5, dtype=jnp.float32), 0)
    assert new["train/loss"] == -1.5
    assert np.isnan(new["train/rmse"])


def test_block_equals_epochs_one_by_one(model):
    losses = [0.5, 0.25, 0.125]
    one_by_one = [new_metrics(model, jnp.asarray(l, dtype=jnp.float32), 10 + i)
                  for i, l in enumerate(losses)]

    # the same three epochs stacked along a leading axis, as a scan over epochs returns them
    per_epoch = [run_logging.metric_arrays(model, jnp.asarray(l, dtype=jnp.float32))
                 for l in losses]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *per_epoch)
    block = run_logging.metric_columns(stacked, first_epoch=10)

    assert block["train/epoch"] == [10.0, 11.0, 12.0]
    assert set(block) == set(one_by_one[0])
    for key, column in block.items():
        assert len(column) == 3
        np.testing.assert_allclose(column, [m[key] for m in one_by_one], rtol=1e-6, err_msg=key)


class _OneCompartment(eqx.Module):
    """Has a z0 with one entry and nothing else, like a one-dimensional MLP model."""
    z0: jnp.ndarray


def test_single_compartment_z0_has_no_index():
    columns = run_logging.metric_columns(
        run_logging.metric_arrays(_OneCompartment(jnp.asarray([2.0])), jnp.asarray(1.0)),
        first_epoch=0)
    assert set(columns) == {"train/loss", "train/rmse", "train/epoch", "model/z0"}
    assert columns["model/z0"] == [2.0]
