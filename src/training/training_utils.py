"""
Utility functions for training
"""
# Responsibilities:
# - checkpoints and helpers
from pathlib import Path
import equinox as eqx
import optax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, Float, PyTree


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