"""
Training step update

Responsibilities:
- Run a single JIT-compatible update step
- Return loss and updated model/opt_state
"""
from __future__ import annotations
from typing import Optional, Any
from jaxtyping import Float, Array
import optax
import equinox as eqx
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
               )-> tuple[eqx.Module, optax.OptState, Float[Array,""]]:
    """
    Completes one step of training

    Parameters
    -----------------
    model: equinox model for neural differential eq
    opt_state : the current state of the optimizer
    optimizer: the choice of optimizer
    loss_fun: a callable for the chosen loss function
    ----------------

    # trainable parameters (leaves)
    """
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model,model_input=model_input, args=args)

    params_before = eqx.filter(model, eqx.is_array)
    updates, opt_state = optimizer.update(grads, opt_state, params = params_before)
    model = eqx.apply_updates(model, updates)

    return model, opt_state, loss
