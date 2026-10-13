"""
Utility functions for training
"""
# Responsibilities:
# - calculates heavy diagnostics during training,
#   checkpoints and helpers
from typing import Any
from pathlib import Path
import equinox as eqx
import optax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, Float, PyTree
from src.data.data_structures import SeriesData
from src.models.base_ode import BaseODE
from src.models.model_utils.model_diagnostics import compute_diags as _compute_diags


def _safe_serialise(pytree: PyTree, path: Path) -> None:
    """
    Write to a temporary file, then rename: the file at `path` is never half-written.
    In case the run crashes while saving, only the temporary file (e.g. checkpoint.tmp)
    is broken; the previous complete file at `path` is left untouched.
    """
    tmp = path.with_suffix(".tmp")
    eqx.tree_serialise_leaves(tmp, pytree)
    tmp.replace(path)
    return None


def save_model(model: eqx.Module, path: Path) -> None:
    """
    safely saves the trained model
    see _safe_serialise
    """
    _safe_serialise(model, path)
    return None


def save_checkpoint(epoch: int, model: eqx.Module, opt_state: optax.OptState, path: Path) -> None:
    """
    safely saves a checkpoint (as the model is training)
    frequency controlled by checkpoint_every in configs
    saved as dict so loading needs a skeleton dict with the same three keys
    """
    _safe_serialise({"epoch": epoch, "model": model, "opt_state": opt_state}, path)
    return None






def calc_diagnostics(epoch: int,
                    model: BaseODE,
                    model_input: SeriesData,
                    zs=None,
                    ) -> dict[str,float]:
    """
    Append scalar diagnostics to history.
    zs: pre-computed trajectory from an explicit solve; avoids a redundant solve inside compute_diags.
    """
    diagnostics = _compute_diags(model, model_input=model_input, zs=zs)

    out: dict[str, float] = {
        "diag/epoch": float(epoch),
    }

    def add_summary(key: str, value: Any) -> None:
        arr = jnp.asarray(value)
        out[f"diag/{key}_mean"] = float(jnp.mean(arr))
        out[f"diag/{key}_rmse"] = float(jnp.sqrt(jnp.mean(arr ** 2)))
        out[f"diag/{key}_maxabs"] = float(jnp.max(jnp.abs(arr)))

    # per flow / deriv / physics-check diagnostics
    for key, value in diagnostics.items():
        if key.startswith(("flow_", "rhs_", "deriv_", "checks/")):
            add_summary(key, value)

    # fixed global name
    for key in (
        "dz_norm",
        "vf_norm",
        "z_norm",
        "dX_dt",
        "dX_dt_norm",
        "channel_norm",
    ):
        if key in diagnostics and diagnostics[key] is not None:
            add_summary(key, diagnostics[key])
    return out


def param_norm(params_tree: PyTree) -> Float[Array, ""]:
    """
    Computes the norm of the training parameters
    """
    leaves = jtu.tree_leaves(params_tree)  # now guaranteed arrays
    if len(leaves) == 0:
        return jnp.array(0.0)
    # avoid Python sum starting from int(0)
    total = jnp.array(0.0, dtype=leaves[0].dtype)
    for leaf in leaves:
        total = total + jnp.linalg.norm(leaf)
    return total


def append_to_store(metrics: dict[str, float],
                    storage: dict[str, list[float]],)-> None:
    """
    simple mutating function
    """
    for k, v in metrics.items():
        storage.setdefault(k, []).append(float(v))