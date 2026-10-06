"""
Utility functions for training
"""
# Responsibilities:
# - checkpoints and helpers
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, Float, PyTree


def save_model(model: eqx.Module, f_name: str) -> None:
    """
    saves the trained model
    """
    eqx.tree_serialise_leaves(f_name, model)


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