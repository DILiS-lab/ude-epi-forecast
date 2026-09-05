"""
Training step update
"""
# Responsibilities:
# - Run a single JIT-compatible update step
# - Return loss and updated model/opt_state
from __future__ import annotations
from typing import Optional, Any, Sequence
from jaxtyping import Float, Array
import optax
import equinox as eqx
import jax.tree_util as jtu
import jax.numpy as jnp
from src.data.data_structures import SeriesData
from src.training.loss_functions import LossFn

@eqx.filter_jit
def train_step(model: eqx.Module,
               opt_state: optax.OptState,
               optimizer: optax.GradientTransformation,
               loss_fn: LossFn,
               *,
               model_input : SeriesData,
               args: Optional[Any] = None,
               freeze : Optional[Sequence[str]] = None,
               )-> tuple[eqx.Module, optax.OptState, Float[Array,""]]:
    """
    Completes one step of training

    Parameters
    -----------------
    model: equinox model for neural differential eq
    opt_state : the current state of the optimizer
    optimizer: the choice of optimizer
    loss_fun: a callable for the chosen loss function
    freeze : e.g. freeze = ("nn_corrections",) or ["nn_corrections"] , must be a tuple
             frozen field still gets its gradient computed and fed to the optimizer,
             we only throw away the update
    ----------------

    # trainable parameters (leaves)
    """
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model,model_input=model_input, args=args)

    # freezing takes in ()
    # NOTE was `if hasattr(...)`, which skipped an unknown name without saying anything
    if freeze is not None:
        for name in freeze:
            if not hasattr(grads, name):
                raise AttributeError(
                    f"unknown freeze target {name!r}: not a field of "
                    f"{type(model).__name__}. Fields: "
                    f"{tuple(type(model).__dataclass_fields__)}"
                )

    params_before = eqx.filter(model, eqx.is_array)
    # grads go in untouched -> frozen mu/nu keep tracking the real gradient, so they are
    # already warm when the freeze lifts
    updates, opt_state = optimizer.update(grads, opt_state, params = params_before)

    # zero the update, not the grad. adam steps on momentum, so a zero grad still moves things
    if freeze is not None:
        for name in freeze:
            subtree = getattr(updates, name)
            updates = eqx.tree_at(
                lambda u, n=name: getattr(u, n),
                updates,
                jtu.tree_map(jnp.zeros_like, subtree),
            )

    model = eqx.apply_updates(model, updates)

    return model, opt_state, loss
