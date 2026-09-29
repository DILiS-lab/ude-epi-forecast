"""
Diagnostics that need the trained model itself (not just its saved arrays).

Everything that can be computed from the stored trajectories -- correction size,
population drift -- lives in src/utils/correction_analysis.py instead.
"""
from __future__ import annotations
from typing import Any, Optional
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.data.data_structures import SeriesData
from src.models.model_utils.nn_utils import make_nn_input
# pylint: disable=trailing-whitespace
# pylint: disable=invalid-name

def resolve_ts_zs(
    model: Any,
    model_input: SeriesData,
    zs: Optional[Float[Array, "T D"]] = None,
) -> tuple[Float[Array, "T"], Float[Array, "T D"]]:
    """
    Normalise ts to shape (T,)

    model_input.ts may arrive as (T, 1) from the data loader; vmap needs (T,).
    If zs is None the model is solved and sol.ts is used (more precise than
    the data-loader timestamps after adaptive stepping).
    """
    ts = model_input.ts

    if ts.ndim == 2 and ts.shape[1] == 1:
        ts = jnp.squeeze(ts, axis=1)

    if zs is None:
        sol = model.solve(model_input=model_input)
        zs  = sol.ys
        ts  = sol.ts

    return ts, zs


def _nn_input_names(model: Any, state_names: list[str]) -> list[str]:
    """Labels for each input the network sees, matching make_nn_input."""
    if model.autonomous:
        return state_names
    if model.nn_input_mode == "time":
        return ["t"]
    return ["t"] + state_names


def nn_input_sensitivity(
    model: Any,
    *,
    model_input: SeriesData,
    args: Optional[Any] = None,
    zs: Optional[Float[Array, "T D"]] = None,
) -> dict[str, Any]:
    """
    Mean |d output / d input| over the solved trajectory for each active NN.

    Computes the full input Jacobian at every timestep via jax.jacobian then
    averages |J| over time. More reliable than first-layer norms for deep
    networks since it captures end-to-end sensitivity across all layers.

    Returns keys:
        input_names            : list[str] — label for each input dimension
        nn_{i}_sensitivity     : (n_inputs,) mean |Jacobian| per input
        nn_{i}_sensitivity_t   : (T, n_inputs) time-resolved sensitivity
    """
    del args
    ts, zs = resolve_ts_zs(model, model_input, zs)

    state_names = list(getattr(model.prior, "state_names",
                               [f"z{j}" for j in range(zs.shape[-1])]))

    results: dict[str, Any] = {"input_names": _nn_input_names(model, state_names)}

    for i, nn in enumerate(model.nn_raw):
        def _abs_jac(t, z, _nn=nn):
            x      = make_nn_input(t, z, model.autonomous, model.nn_input_mode, N=model.N)
            J      = jax.jacobian(_nn)(x)          # (out_size, n_inputs)
            abs_J  = jnp.mean(jnp.abs(J), axis=0)  # (n_inputs,)
            return abs_J

        sens_t    = jax.vmap(_abs_jac)(ts, zs)    # (T, n_inputs)
        sens_mean = jnp.mean(sens_t, axis=0)       # (n_inputs,)

        results[f"nn_{i}_sensitivity"]   = sens_mean
        results[f"nn_{i}_sensitivity_t"] = sens_t

    return results
