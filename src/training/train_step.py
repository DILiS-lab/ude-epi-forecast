"""
Training step update

Responsibilities:
- Run a single JIT-compatible update step
- Return loss and updated model/opt_state
- train_epochs: many steps in one lax.scan, with each epoch's metrics
"""
from __future__ import annotations
from typing import Optional, Any
from jaxtyping import Float, Array
import jax
import optax
import equinox as eqx
from src.data.data_structures import SeriesData
from src.training.loss_functions import LossFn
from src.utils import run_logging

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



@eqx.filter_jit
def train_epochs(model: eqx.Module,
                 opt_state: optax.OptState,
                 optimizer: optax.GradientTransformation,
                 loss_fn: LossFn,
                 n_epochs: int,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> tuple[eqx.Module, optax.OptState, dict[str, Array]]:
    """
    n_epochs of train_step in one jax.lax.scan: one compiled program for a whole stage, with
    no return to the host between epochs. Each epoch also computes its metrics
    (run_logging.metric_arrays), so the history keeps one row per epoch.

    Returns:
        model     - the model after n_epochs updates
        opt_state - the optimiser state after n_epochs updates
        metrics   - run_logging.metric_arrays of every epoch, stacked (leading axis = epoch);
                    run_logging.metric_columns turns them into history columns

    Args:
        model, opt_state, optimizer, loss_fn, model_input, args - as for train_step
        n_epochs - number of updates; a Python int, so static (a new value compiles again)
    """
    # the scan carries only the arrays; the rest of the model (solver, flags, ...) is fixed
    params, static = eqx.partition(model, eqx.is_array)

    def epoch(carry, _):
        params, opt_state = carry
        model = eqx.combine(params, static)
        model, opt_state, loss = train_step(model, opt_state, optimizer, loss_fn,
                                            model_input=model_input, args=args)
        metrics = run_logging.metric_arrays(model, loss)
        return (eqx.filter(model, eqx.is_array), opt_state), metrics

    (params, opt_state), metrics = jax.lax.scan(epoch, (params, opt_state), None,
                                                length=n_epochs)
    return eqx.combine(params, static), opt_state, metrics
