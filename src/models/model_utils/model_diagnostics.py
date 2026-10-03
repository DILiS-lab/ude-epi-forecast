"""
Diagnostic utilities for UDE, NODE models.
"""
from __future__ import annotations
from typing import Any, Optional
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from src.data.data_structures import SeriesData
from src.models.model_utils.nn_utils import make_nn_input
from src.models.ude import UDE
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


# ---------------------------------------------------------------------------
# diagnostics called outside the JIT boundary every diag_every epochs
# ---------------------------------------------------------------------------

def compartment_conservation(
    zs: Float[Array, "T D"],
    N: float,
) -> dict[str, float]:
    """
    Measures how well the compartmental model conserves population.

    For a well-behaved SEIR/SIR model, sum(z_i) = N at all times.
    NN corrections at interaction_level=deriv can break this.

    Returns mean and max absolute fractional deviation |∑z_i/N - 1| over trajectory.
    Values near 0 = conservation holds; values > 0.01 suggest the NN is
    pushing mass in or out of the system.
    """
    deviation = jnp.abs(jnp.sum(zs, axis=-1) / N - 1.0)   # (T,)
    return {
        "conservation/mean_violation": float(jnp.mean(deviation)),
        "conservation/max_violation":  float(jnp.max(deviation)),
    }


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

    if model.transform is None:
        zs_phys = zs
    else:
        zs_phys = jax.vmap(model.transform.decode)(zs)

    dz_terms = jax.vmap(
        lambda t, z: model.vector_field(t, z, args))(ts, zs_phys)
    diagnostics: dict[str, jnp.ndarray] = {
        "dz_norm": jnp.linalg.norm(dz_terms, axis=1),
    }

    prior_flows_stack = jax.vmap(
        lambda t, z: jnp.stack(model.prior.base_flows(t, z, args)))(ts, zs)  # (T, n_flows)
    prior_rhs_stack = jax.vmap(
        lambda t, z: model.prior.derivs(t, z, args))(ts, zs)

    diagnostics.update(compartment_conservation(zs, model.N))

    if len(model.active_idx) == 0:  # pure prior
        return diagnostics

    diagnostics.update({
        "prior_flow_norm": jnp.linalg.norm(prior_flows_stack, axis=1),
        "prior_rhs_norm":  jnp.linalg.norm(prior_rhs_stack,  axis=1),
    })

    # relative variation of the states and of the NN corrections over the
    # trajectory: rel_ptp / rel_std distinguish a genuinely constant correction
    # from one that only looks flat because its magnitude is small.
    diagnostics.update(
        state_variation(zs, getattr(model.prior, "state_names", None))
    )
    correction = model.evaluate_correction(ts, zs)
    diagnostics.update(
        correction_variation(correction, model.correction_labels)
    )

    def _nn_outs_raw(t, z):
        # Raw network output, before the link. model.interaction() applies the
        # link (and, for additive, link_inv on the object) itself -- passing an
        # already-linked value here would apply it twice and disagree with what
        # was actually integrated.
        x = make_nn_input(t, z, model.autonomous, model.nn_input_mode, N=model.N)
        return tuple(jnp.squeeze(nn(x)) for nn in model.nn_raw)

    eps = 1e-10

    # Route every level through model.interaction() -- the same call the
    # integrator uses -- instead of reimplementing per-interaction_type
    # arithmetic here. That reimplementation used to hand-compute the additive
    # case as `base + alpha*nn_out`, which is only correct when link/link_inv
    # are the identity (true for derivative_additive by coincidence, false for
    # parameter_additive, whose real formula is link(link_inv(base)+alpha*raw)).
    if model.interaction_level == "process":
        def _corrected(t, z, obj_t):
            return model.interaction(obj_t, _nn_outs_raw(t, z))
        corrected_stack = jax.vmap(_corrected)(ts, zs, prior_flows_stack)

        for base_idx in model.active_idx:
            base  = prior_flows_stack[:, base_idx]
            total = corrected_stack[:, base_idx]
            delta = total - base
            diagnostics[f"flow_{base_idx}_base"]           = base
            diagnostics[f"flow_{base_idx}_total"]          = total
            diagnostics[f"flow_{base_idx}_delta"]          = delta
            diagnostics[f"flow_{base_idx}_relative_delta"] = jnp.abs(delta) / (jnp.abs(base) + eps)
            diagnostics[f"flow_{base_idx}_ratio"]          = total / (base + eps)

    elif model.interaction_level == "parameter":
        kinetic_names = model.prior.kinetic_parameter_names
        base_values_stack = jnp.stack(
            [jnp.full_like(ts, getattr(model.prior, n)()) for n in kinetic_names], axis=1
        )  # (T, n_params)

        def _corrected(t, z, obj_t):
            return model.interaction(obj_t, _nn_outs_raw(t, z))
        corrected_stack = jax.vmap(_corrected)(ts, zs, base_values_stack)

        for param_idx in model.active_idx:
            name  = kinetic_names[param_idx]
            base  = base_values_stack[:, param_idx]
            total = corrected_stack[:, param_idx]
            delta = total - base
            diagnostics[f"parameter_{name}_base"]           = base
            diagnostics[f"parameter_{name}_total"]          = total
            diagnostics[f"parameter_{name}_delta"]          = delta
            diagnostics[f"parameter_{name}_relative_delta"] = jnp.abs(delta) / (jnp.abs(base) + eps)
            diagnostics[f"parameter_{name}_ratio"]          = total / (base + eps)

    else:  # deriv-level correction
        state_names = getattr(model.prior, "state_names", None)

        def _corrected(t, z, obj_t):
            return model.interaction(obj_t, _nn_outs_raw(t, z))
        corrected_stack = jax.vmap(_corrected)(ts, zs, prior_rhs_stack)

        for state_idx in model.active_idx:
            name  = state_names[state_idx] if state_names is not None else str(state_idx)
            base  = prior_rhs_stack[:, state_idx]
            total = corrected_stack[:, state_idx]
            delta = total - base
            diagnostics[f"deriv_{name}_prior"]           = base
            diagnostics[f"deriv_{name}_total"]           = total
            diagnostics[f"deriv_{name}_delta"]           = delta
            diagnostics[f"deriv_{name}_relative_delta"]  = jnp.abs(delta) / (jnp.abs(base) + eps)
            diagnostics[f"deriv_{name}_ratio"]           = total / (base + eps)

    return diagnostics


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

    Input names are inferred from model.prior.state_names + 't' prefix if
    the model is non-autonomous.

    Returns keys:
        input_names            : list[str] — label for each input dimension
        nn_{i}_sensitivity     : (n_inputs,) mean |Jacobian| per input
        nn_{i}_sensitivity_t   : (T, n_inputs) time-resolved sensitivity
    """
    del args
    ts, zs = resolve_ts_zs(model, model_input, zs)

    state_names = list(getattr(model.prior, "state_names",
                               [f"z{j}" for j in range(zs.shape[-1])]))
    input_names = state_names if model.autonomous else ["t"] + state_names

    results = {"input_names": input_names}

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


def compute_diags(model: Any,
                    *,
                    model_input: SeriesData,
                    args: Optional[Any] = None,
                    zs: Optional[Float[Array, "T D"]] = None,
) -> dict[str, jnp.ndarray]:
    """
    Dispatch to the diagnostics for the model's type.
    """
    fn = ude_diagnostics if isinstance(model, UDE) else node_diagnostics
    return fn(model, model_input=model_input, args=args, zs=zs)


def relative_variation(
    x: Float[Array, "T"],
    eps: float = 1e-10,
) -> dict[str, float]:
    """
    Relative variation of a 1D trajectory.
    ptp : peak to peak.

    Useful for checking whether a correction is genuinely constant or only
    appears constant because its absolute magnitude is small: rel_std / rel_ptp
    normalise the spread by the mean magnitude.
    """
    scale = jnp.mean(jnp.abs(x))

    return {
        "mean":     float(jnp.mean(x)),
        "std":      float(jnp.std(x)),
        "ptp":      float(jnp.ptp(x)),
        "rel_std":  float(jnp.std(x) / (scale + eps)),
        "rel_ptp":  float(jnp.ptp(x) / (scale + eps)),
    }


def state_variation(
    zs: Float[Array, "T D"],
    state_names: list[str] | tuple[str, ...] | None = None,
    eps: float = 1e-10,
) -> dict[str, float]:
    """
    Relative variation of each state over the solved trajectory.
    """
    D = zs.shape[1]

    if state_names is None:
        state_names = [f"z{i}" for i in range(D)]

    diagnostics: dict[str, float] = {}

    for i, name in enumerate(state_names):
        stats = relative_variation(zs[:, i], eps)
        diagnostics[f"{name}_rel_std"] = stats["rel_std"]
        diagnostics[f"{name}_rel_ptp"] = stats["rel_ptp"]

    return diagnostics


def correction_variation(
    correction: Float[Array, "T n_active"],
    correction_labels: list[str] | tuple[str, ...] | None = None,
    eps: float = 1e-10,
) -> dict[str, float]:
    """
    Relative variation of each active NN correction over the solved trajectory.

    Keys are suffixed "_correction_rel_*" (not "_rel_*") so they don't collide
    with state_variation's keys when a deriv-level correction shares a name
    with a state (e.g. correction on "S" vs state "S").
    """
    n_active = correction.shape[1]

    if correction_labels is None:
        correction_labels = [f"correction_{i}" for i in range(n_active)]

    diagnostics: dict[str, float] = {}

    for i, name in enumerate(correction_labels):
        stats = relative_variation(correction[:, i], eps)
        diagnostics[f"{name}_correction_rel_std"] = stats["rel_std"]
        diagnostics[f"{name}_correction_rel_ptp"] = stats["rel_ptp"]

    return diagnostics
