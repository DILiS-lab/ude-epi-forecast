"""
Shared neural network utilities used across model architectures and priors.
Options


"""
# pylint: disable=invalid-name
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Float, Array

from collections.abc import Mapping

TIME_OPTIONS = ("raw", "fourier")
COMPARTMENT_OPTIONS = ("raw", "log", "normalized")

def parse_nn_input_mode(nn_input_mode, state_names):
    """
    Checking for wrong nn_input
    """
    #  enforce type
    is_mapping = isinstance(nn_input_mode, Mapping)
    if is_mapping is False:
        raise ValueError(
            f"nn_input_mode must be a dict, e.g. {{t: raw, I: log}}, "
            f"got {nn_input_mode!r} ({type(nn_input_mode).__name__})"
        )

    # empty dict
    if len(nn_input_mode) == 0:
        raise ValueError(
            f" no nn_input given , got {nn_input_mode}"
        )

    # dict but wrong names
    unknown = [key for key in nn_input_mode if key not in ("t", *state_names)]
    if len(unknown) >=1:
        raise ValueError(
            f"unknown key in nn_input_mode: got {unknown}, "
            f"allowed: {('t', *state_names)}"
            )


    nn_inputs = []
    for name in ("t", *state_names):          # this fixes the order
        if name not in nn_input_mode:
            continue                          # not listed = not seen
        option = nn_input_mode[name]
        allowed = TIME_OPTIONS if name == "t" else COMPARTMENT_OPTIONS
        if option not in allowed:
            raise ValueError(
                f"got bad option={option}, name={name}, "
                f"allowed is {allowed}"
            )

        nn_inputs.append((name, option))
    return tuple(nn_inputs)



def make_nn_input(
    t: Float[Array, ""],
    z: Float[Array, "D"],
    nn_inputs: tuple[tuple[str, str], ...],
    state_names: tuple[str, ...],
    N: float | None = None,
    t_scale: float| None = None,
    periods: tuple[float, ...]| None = None,
) -> Float[Array, "..."]:
    """
    Build the input vector the correction network sees at (t, z).

    Args:
        t - current model time (rescaled; time in days is t * t_scale)
        z - current state vector, shape (D,)
        nn_inputs - what the network sees, as (name, option) pairs from parse_nn_input_mode,
            e.g. (("t", "raw"), ("I", "normalized"))
        state_names - prior.state_names, the order of z: z[i] is state_names[i]
        N - population of dataset
        t_scale - scaling of time
        periods - tuple of user chosen periodicity in data

    Returns:
        nn_input - input vector for the correction network, in the order of nn_inputs. Length:
            one per pair, except ("t", "fourier"): 1 + 2 * len(periods) (t, then sin and cos)
    """
    t_vec = jnp.atleast_1d(jnp.asarray(t, dtype=z.dtype))

    parts = []
    for name, option in nn_inputs:
        if name == "t":
            if option == "raw":
                parts.append(t_vec)
            elif option == "fourier":
                if t_scale is None:
                    raise ValueError("Fourier features needs t_scale")
                if periods is None:
                    raise ValueError("Fourier features needs periods")
                parts.append(fourier_time_features(t_vec, t_scale, periods))
            continue

        z_i = z[state_names.index(name)]
        if option == "raw":
            parts.append(jnp.atleast_1d(z_i))
        elif option == "normalized":
            # population-normalized state z/N: dimensionless, invariant to the data
            # scale c (since z and N both carry the c). t is left unscaled.
            if N is None:
                raise ValueError("option 'normalized' requires N to be passed")
            parts.append(jnp.atleast_1d(z_i / N))
        elif option == "log":
            # TODO: log(1 + people) / log(1 + N in people), see .claude/nn_input_plan.md
            raise NotImplementedError("nn_input_mode option 'log' is not written yet")

    return jnp.concatenate(parts, axis=0)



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
