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
    N: float | None = None,
    t_scale: float| None = None,
    periods: tuple[float, ...]| None = None,
    nn_input_mode: str = "full_state",
) -> Float[Array, "..."]:
    """
    Build the input vector the correction network sees at (t, z).

    Args:
        t - current model time (rescaled; time in days is t * t_scale)
        z - current state vector, shape (D,)
        autonomous - if True the input is z only and nn_input_mode is ignored
        N - population of dataset
        t_scale - scaling of time
        periods - tuple of user chosen periodicity in data
        nn_input_mode - which features the network sees;
            'time', 'full_state',
            'normalized_state' or 'fourier_time'

    Returns:
        nn_input - input vector for the correction network. Length:
            D if autonomous,
            1 for 'time',
            D + 1 for 'full_state' and 'normalized_state',
            1 + 2 * len(periods) for 'fourier_time' (t, then sin and cos)
    """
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

    if nn_input_mode == "fourier_time":
        if t_scale is None:
            raise ValueError("Fourier features needs t_scale")
        if periods is None:
            raise ValueError("Fourier features needs periods")

        fourier_features = fourier_time_features(t_vec, t_scale, periods)
        return fourier_features

    raise ValueError(
        f"Unknown nn_input_mode: {nn_input_mode!r}; "
        "expected one of: 'time', 'full_state', 'normalized_state', 'fourier_time'"
        )



def scale_final_layer_weights(mlp: eqx.nn.MLP, scale: float) -> eqx.nn.MLP:
    """
    Returns:
        mlp - eqx MLP with final layer weights scaled to scale

    Args:
        mlp - the network whose final layer weights are scaled
        scale - factor multiplying the final layer weights; small values
            start the network output near zero
    """
    where = lambda m: m.layers[-1].weight
    return eqx.tree_at(where, mlp, replace_fn=lambda w: w * scale)



def fourier_time_features(t_vec: Float[Array, "1"],
                 t_scale: float,
                 periods: tuple[float, ...],)-> Float[Array, "..."]:
    """
    t followed by sin and cos of t at each period.
    periods in units of time, since they come from config, are not scaled

    Returns:
        fourier_features - [t, sin(a_1), ..., sin(a_k), cos(a_1), ..., cos(a_k)]
            with a_i = 2 * pi * t * t_scale / periods[i]; length 2k+1

    Args:
        t_vec   - current model time (may be scaled)
        t_scale - days per unit of model time, so t * t_scale is time in days
        periods - periods in days, e.g. (365.0,) for yearly seasonality
    """
    physical_time = t_vec * t_scale
    angle = 2.0 * jnp.pi * (physical_time) / jnp.asarray(periods)
    features = [jnp.sin(angle), jnp.cos(angle)] # list of two 1D arrays
    fourier_modes = jnp.concatenate(features)
    fourier_features = jnp.concatenate([t_vec, fourier_modes], axis=0)
    return fourier_features
