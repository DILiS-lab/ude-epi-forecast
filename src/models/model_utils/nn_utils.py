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
    raise ValueError(f"Unknown nn_input_mode: {nn_input_mode!r}")


def scale_final_layer_weights(mlp: eqx.nn.MLP, scale: float) -> eqx.nn.MLP:
    where = lambda m: m.layers[-1].weight
    return eqx.tree_at(where, mlp, replace_fn=lambda w: w * scale)
