"""
Diagnostic utilities for UDE, NODE, and NCDE models.
"""
from __future__ import annotations
from typing import Any, Optional
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.data.model_input import SeriesData, CDEData
from src.models.model_utils.nn_utils import make_nn_input

# pylint: disable=trailing-whitespace
# pylint: disable=invalid-name
# pylint: disable=unused-argument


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

    zs = jnp.asarray(zs)
    # if model.transform is None:
    #     u = None
    #     z_phys = zs
    # else:
    #     u = z
    #     z_phys = model.transform.decode(u)
    return ts, zs


# ---------------------------------------------------------------------------
# Tier-2 diagnostics — called outside the JIT boundary every diag_every epochs
# ---------------------------------------------------------------------------

def node_diagnostics(
    model: Any,
    *,
    model_input: SeriesData,
    args: Optional[Any] = None,
    zs: Optional[Float[Array, "T D"]] = None,
) -> dict[str, jnp.ndarray]:
    """Full-trajectory vector-field norms for a pure NODE (BaseODE / MlpNode)."""
    ts, zs = resolve_ts_zs(model, model_input, zs)
    dz = jax.vmap(lambda t, z: model.vector_field(t, z, args))(ts, zs)
    return {"dz_norm": jnp.linalg.norm(dz, axis=1)}


def ude_diagnostics(
    model: Any,
    *,
    model_input: SeriesData,
    args: Optional[Any] = None,
    zs: Optional[Float[Array, "T D"]] = None,
) -> dict[str, jnp.ndarray]:
    """Full-trajectory diagnostics for a ModularUDE — prior vs NN contribution."""
    ts, zs = resolve_ts_zs(model, model_input, zs)

    zs_phys = zs  # placeholder for future latent transform
    dz_terms = jax.vmap(
        lambda t, z: model.vector_field(t, z, args))(ts, zs_phys)
    diagnostics: dict[str, jnp.ndarray] = {
        "dz_norm": jnp.linalg.norm(dz_terms, axis=1),
    }

    prior_flows_stack = jax.vmap(
        lambda t, z: jnp.stack(model.prior.base_flows(t, z, args)))(ts, zs)  # (T, n_flows)
    prior_rhs_stack = jax.vmap(
        lambda t, z: model.prior.derivs(t, z, args))(ts, zs)

    tol = 0.01
    diagnostics["simplex_violations"] = int(jnp.sum(
        jnp.abs(jnp.sum(zs, axis=-1) / model.N - 1.0) > tol
    ))

    if len(model.active_idx) == 0:  # pure prior
        return diagnostics

    diagnostics.update({
        "prior_flow_norm": jnp.linalg.norm(prior_flows_stack, axis=1),
        "prior_rhs_norm":  jnp.linalg.norm(prior_rhs_stack,  axis=1),
    })

    def _nn_outs(t, z):
        x = make_nn_input(t, z, model.autonomous, model.nn_input_mode)
        return jnp.stack([jnp.squeeze(nn(x)) for nn in model.nn_raw])

    nn_outputs = jax.vmap(_nn_outs)(ts, zs)  # (T, n_active)
    eps = 1e-10

    if model.interaction_level == "flow":
        for nn_idx, base_idx in enumerate(model.active_idx):
            base    = prior_flows_stack[:, base_idx]
            nn_out  = nn_outputs[:, nn_idx]
            alpha_i = model.active_alpha[nn_idx]

            if model.interaction_type == "perturbative":
                modulator = 1.0 + alpha_i * nn_out
                mod_flow  = base * modulator
            elif model.interaction_type == "gating":
                modulator = nn_out
                mod_flow  = base * nn_out
            elif model.interaction_type == "additive":
                modulator = alpha_i * nn_out
                mod_flow  = base + modulator
            else:  # replacement
                modulator = nn_out
                mod_flow  = nn_out

            difference = mod_flow - base
            diagnostics[f"flow_{base_idx}_base"]           = base
            diagnostics[f"flow_{base_idx}_mod_flow"]       = mod_flow
            diagnostics[f"flow_{base_idx}_modulator"]      = modulator
            diagnostics[f"flow_{base_idx}_delta"]          = difference
            diagnostics[f"flow_{base_idx}_relative_delta"] = jnp.abs(difference) / (jnp.abs(base) + eps)
            diagnostics[f"flow_{base_idx}_ratio"]          = mod_flow / (base + eps)

    else:  # deriv-level correction
        state_names = getattr(model.prior, "state_names", None)
        for nn_idx, state_idx in enumerate(model.active_idx):
            prior_deriv = prior_rhs_stack[:, state_idx]
            nn_out      = nn_outputs[:, nn_idx]
            alpha_i     = model.active_alpha[nn_idx]

            if model.interaction_type == "perturbative":
                correction = prior_deriv * alpha_i * nn_out
                total      = prior_deriv * (1.0 + alpha_i * nn_out)
            elif model.interaction_type == "gating":
                correction = prior_deriv * nn_out - prior_deriv
                total      = prior_deriv * nn_out
            elif model.interaction_type == "additive":
                correction = alpha_i * nn_out
                total      = prior_deriv + correction
            else:  # replacement
                correction = nn_out
                total      = nn_out

            name = state_names[state_idx] if state_names is not None else str(state_idx)
            diagnostics[f"deriv_{name}_prior"]      = prior_deriv
            diagnostics[f"deriv_{name}_correction"] = correction
            diagnostics[f"deriv_{name}_total"]      = total
            diagnostics[f"deriv_{name}_delta"]      = total - prior_deriv
            diagnostics[f"deriv_{name}_rel_delta"]  = jnp.abs(total - prior_deriv) / (jnp.abs(prior_deriv) + eps)
            diagnostics[f"deriv_{name}_ratio"]      = total / (prior_deriv + eps)

    return diagnostics


def ncde_diagnostics(
    model: Any,
    *,
    model_input: CDEData,
    args: Optional[Any] = None,
    zs: Optional[Float[Array, "T H"]] = None,
) -> dict[str, jnp.ndarray]:
    """Full-trajectory diagnostics for NcdeNode / NcdeUde — control-field norms."""
    ts, zs = resolve_ts_zs(model, model_input, zs)

    control = model.get_control(model_input)

    vf = jax.vmap(
        lambda t, z: model.vector_field(t, z, args=args))(ts, zs)         # (T, H, C)
    dX_dt = jax.vmap(
        control.derivative)(ts)                                           # (T, C)
    dz = jax.vmap(
        lambda t, z: model.latent_dzdt(t, z, control, args=args))(ts, zs)  # (T, H)

    vf_norm = jnp.linalg.norm(vf, axis=(1, 2))          # (T,)
    dz_norm = jnp.linalg.norm(dz, axis=1)               # (T,)
    z_norm = jnp.linalg.norm(zs, axis=1)                # (T,)
    dX_dt_norm = jnp.linalg.norm(dX_dt, axis=1)         # (T,)
    channel_norms = jnp.linalg.norm(vf, axis=1)         # (T, C)

    return {
        "vf_norm": vf_norm,
        "dz_norm": dz_norm,
        "z_norm": z_norm,
        "dX_dt_norm": dX_dt_norm,
        "channel_norms": channel_norms,
    }


def forecast_node_diagnostics(
    model: Any,
    *,
    ts: Float[Array, "T"],
    zs: Float[Array, "T H"],
    args: Optional[Any] = None,
) -> dict[str, jnp.ndarray]:
    """Norms for the forecast-window NODE trajectory (no control signal).

    Takes pre-computed ts/zs from the forecast solve — there is no model_input
    for the forecast window, so resolve_ts_zs is not applicable here.
    """
    ts = jnp.asarray(ts, dtype=jnp.float32)
    zs = jnp.asarray(zs, dtype=jnp.float32)

    g = jax.vmap(lambda t, z: model.node_rhs(t, z, args))(ts, zs)

    return {
        "forecast/node_rhs_norm": jnp.linalg.norm(g, axis=1),
        "forecast/z_norm": jnp.linalg.norm(zs, axis=1),
    }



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

    NOTE: CLAUDE made

    Mean |∂output/∂input| over the solved trajectory for each active NN.

    Computes the full input Jacobian at every timestep via jax.jacobian then
    averages |J| over time. More reliable than first-layer norms for deep
    networks since it captures end-to-end sensitivity across all layers.

    Input names are inferred from model.prior.state_names + 't' prefix if
    the model is non-autonomous.

    Returns keys:
        input_names            : list[str] — label for each input dimension
        nn_{i}_sensitivity     : (n_inputs,) mean |Jacobian| per input
        nn_{i}_sensitivity_t   : (T, n_inputs) time-resolved sensitivity
    """
    ts, zs = resolve_ts_zs(model, model_input, zs)

    state_names = list(getattr(model.prior, "state_names",
                               [f"z{j}" for j in range(zs.shape[-1])]))
    input_names = state_names if model.autonomous else ["t"] + state_names

    results: dict[str, Any] = {"input_names": input_names}

    for i, nn in enumerate(model.nn_raw):
        def _abs_jac(t, z, _nn=nn):
            x      = make_nn_input(t, z, model.autonomous, model.nn_input_mode)
            J      = jax.jacobian(_nn)(x)          # (out_size, n_inputs)
            abs_J  = jnp.mean(jnp.abs(J), axis=0)  # (n_inputs,)
            return abs_J

        sens_t    = jax.vmap(_abs_jac)(ts, zs)    # (T, n_inputs)
        sens_mean = jnp.mean(sens_t, axis=0)       # (n_inputs,)

        results[f"nn_{i}_sensitivity"]   = sens_mean
        results[f"nn_{i}_sensitivity_t"] = sens_t

    return results


def compute_diags(
    model: Any,
    *,
    model_input: SeriesData,
    args: Optional[Any] = None,
    zs: Optional[Float[Array, "T D"]] = None,
) -> dict[str, jnp.ndarray]:
    """
    orchestrator
    """
    # Lazy imports break the circular chain:
    # model_diagnostics → modular_ude → training_utils → model_diagnostics
    from src.models.modular_ude import ModularUDE
    from src.models.ncde import NcdeNode
    from src.models.ncde_ude import NcdeUde
    registry = {
        ModularUDE: ude_diagnostics,
        NcdeNode:   ncde_diagnostics,
        NcdeUde:    ncde_diagnostics,
    }
    fn = registry.get(type(model), node_diagnostics)
    return fn(model, model_input=model_input, args=args, zs=zs)
