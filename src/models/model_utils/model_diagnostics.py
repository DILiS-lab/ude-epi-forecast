"""
Inspection tools for a trained UDE's neural networks: which inputs the networks
respond to (nn_input_sensitivity) and the first-layer weights
(nn_first_layer_weights). Not called by the training or post-run pipeline; kept
for analysis such as an NN input ablation.

The correction the networks applied is not computed here: post_run_analysis
saves it as base_values_traj / correction_traj.
"""
from __future__ import annotations
from typing import Any, Optional
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.data.data_structures import SeriesData
# pylint: disable=trailing-whitespace
# pylint: disable=invalid-name

def resolve_ts_zs(
    model: Any,
    model_input: SeriesData,
    zs: Optional[Float[Array, "G D"]] = None,
) -> tuple[Float[Array, "G"], Float[Array, "G D"]]:
    """
    Normalise ts to shape (G,)

    The model is solved on the window's grid (model_input.grid_ts), so zs is on the
    grid and ts must be too. grid_ts may arrive as (G, 1); vmap needs (G,).
    If zs is None the model is solved and sol.ts is used (more precise than
    the data-loader timestamps after adaptive stepping).

    Returns:
        ts - grid times, model time, shape (G,)
        zs - states on the grid, shape (G, D)
    """
    ts = model_input.grid_ts

    if ts.ndim == 2 and ts.shape[1] == 1:
        ts = jnp.squeeze(ts, axis=1)

    if zs is None:
        sol = model.solve(model_input=model_input)
        zs  = sol.ys
        ts  = sol.ts

    return ts, zs


def nn_first_layer_weights(model: Any) -> dict[str, jnp.ndarray]:
    """
    Extract the first-layer weight matrix and input column L2-norms from
    each NN in model.nn_raw (ModularUDE).

    For an eqx.nn.MLP with input [t, S, E, I, R], W has shape (width, 5) and
    col_norms[i] = ||W[:,i]||_2  is a proxy for how much the first layer
    amplifies input i before any activation is applied.

    Assumes the NN is an eqx.nn.MLP (layers[0] is the first Linear layer).
    """
    results: dict[str, jnp.ndarray] = {}
    for i, nn in enumerate(model.nn_raw):
        W         = nn.layers[0].weight           # (width, n_inputs)
        col_norms = jnp.linalg.norm(W, axis=0)   # (n_inputs,)
        results[f"nn_{i}_W"]         = W
        results[f"nn_{i}_col_norms"] = col_norms
    return results


def nn_input_sensitivity(
    model: Any,
    *,
    model_input: SeriesData,
    args: Optional[Any] = None,
    zs: Optional[Float[Array, "T D"]] = None,
) -> dict[str, Any]:
    """

    Mean |∂output/∂input| over the solved trajectory for each active NN.

    Computes the full input Jacobian at every timestep via jax.jacobian then
    averages |J| over time. More reliable than first-layer norms for deep
    networks since it captures end-to-end sensitivity across all layers.

    Input names follow model.nn_inputs, see _nn_input_names.

    Returns keys:
        input_names            : list[str] — label for each input dimension
        nn_{i}_sensitivity     : (n_inputs,) mean |Jacobian| per input
        nn_{i}_sensitivity_t   : (T, n_inputs) time-resolved sensitivity

    Args:
        model - the trained UDE; reads nn_raw, nn_inputs and periods
        model_input - data window (scaled) whose grid the model is solved on
        args - unused
        zs - states on the grid, shape (T, D); None solves the model for them
    """
    del args
    ts, zs = resolve_ts_zs(model, model_input, zs)

    input_names = _nn_input_names(model)

    results = {"input_names": input_names}

    for i, nn in enumerate(model.nn_raw):
        def _abs_jac(t, z, _nn=nn):
            x      = model.nn_input(t, z)
            J      = jax.jacobian(_nn)(x)          # (out_size, n_inputs)
            abs_J  = jnp.mean(jnp.abs(J), axis=0)  # (n_inputs,)
            return abs_J

        sens_t    = jax.vmap(_abs_jac)(ts, zs)    # (T, n_inputs)
        sens_mean = jnp.mean(sens_t, axis=0)       # (n_inputs,)

        results[f"nn_{i}_sensitivity"]   = sens_mean
        results[f"nn_{i}_sensitivity_t"] = sens_t

    return results


def _nn_input_names(model: Any) -> list[str]:
    """
    One label per network input, in the order make_nn_input builds them.

    Returns:
        input_names - e.g. ['t', 'S', 'I/N', 'log I'] for raw, normalized and log inputs,
            ['t', 'sin_365', 'sin_7', 'cos_365', 'cos_7'] for t: fourier
            with periods (365, 7)

    Args:
        model - the UDE; reads nn_inputs and periods
    """
    input_names = []
    for name, option in model.nn_inputs:
        if option == "fourier":
            periods = [f"{p:g}" for p in model.periods]   # 365.0 -> '365'
            input_names += ["t"] + [f"sin_{p}" for p in periods] + [f"cos_{p}" for p in periods]
        elif option == "normalized":
            input_names.append(f"{name}/N")
        elif option == "log":
            input_names.append(f"log {name}")
        else:
            input_names.append(name)
    return input_names
