"""
Shared neural network utilities used across model architectures and priors.
"""
# pylint: disable=invalid-name
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Float, Array


def make_nn_input(
    t: Float[Array, ""],
    z: Float[Array, "D"],
    autonomous: bool,
    nn_input_mode: str = "full_state",
    state_indices: tuple[int, ...] | None = None,
    N: float | None = None,
) -> Float[Array, "..."]:
    if autonomous:
        return z
    t_vec = jnp.atleast_1d(jnp.asarray(t, dtype=z.dtype))
    if nn_input_mode == "time":
        return t_vec
    if nn_input_mode == "full_state":
        return jnp.concatenate([t_vec, z], axis=0)
    if nn_input_mode == "normalized_state":
        # population-normalized state z/N: dimensionless, invariant to the data
        # scale c (since z and N both carry the c). t is left unscaled.
        if N is None:
            raise ValueError("nn_input_mode='normalized_state' requires N to be passed")
        return jnp.concatenate([t_vec, z / N], axis=0)
    if nn_input_mode == "subset":
        return jnp.concatenate([t_vec, z[jnp.array(state_indices)]], axis=0)

    if nn_input_mode == "log_transform_subset":
        to_scale = z[jnp.array(state_indices)]
        log_scaled = jnp.log(to_scale)
        #log_z = jnp.log(z)
        return jnp.concatenate([t_vec,log_scaled ])
    raise ValueError(f"Unknown nn_input_mode: {nn_input_mode!r}")


def scale_final_layer_weights(mlp: eqx.nn.MLP, scale: float) -> eqx.nn.MLP:
    where = lambda m: m.layers[-1].weight
    return eqx.tree_at(where, mlp, replace_fn=lambda w: w * scale)


def incidence_coefficient(
    z: Float[Array, "D"],
    beta: Float[Array, ""],
    N: float,
    *,
    s_idx: int = 0,
    i_idx: int = 2,
) -> Float[Array, ""]:
    """
    State-dependent coefficient equal to the SEIR incidence flow:

        lambda = beta * S * I / N,   with S = z[s_idx], I = z[i_idx].

    Mirrors the incidence term in PriorSeir.base_flows (beta / N * S * I).
    Defaults (s_idx=0, i_idx=2) match the SEIR state ordering (S, E, I, R).
    """
    S = z[s_idx]
    I = z[i_idx]
    return beta * S * I / N
