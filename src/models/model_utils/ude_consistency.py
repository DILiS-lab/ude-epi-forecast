"""
UDE interaction consistency rules; based on theory work we focus on four types
and instead of final activation functions we actually just use a link function
and instead of an OmegaConf resolver we can use a factory


The neural correction  range (its final activation) is depends on
 the object's domain and interaction type.
 this resolves that


NOTE: max(alpha) = 1
- perturbative  f*(1 + alpha*m):  codomain(NN) =  (-1/alpha, inf);
- additive      object + alpha*m:  softplus keeps m >= 0 so the
- replacement   the NN flow/par-> softplus; deriv -> identity.

"""

import jax
import jax.numpy as jnp


def identity(x):
    """ jax.nn has no identity func"""
    return x


# None is for pure ODE
CONSTRUCTIONS = {
    "process_perturbative":   ("flow",      "perturbative", jnp.expm1),
    "parameter_perturbative": ("parameter", "perturbative", jnp.expm1),
    "parameter_additive":     ("parameter", "additive",     jax.nn.softplus),
    "process_replacement":    ("flow",      "replacement",  jax.nn.softplus),
    "derivative_additive":    ("deriv",     "additive",     identity),
    "none":                   ("flow",      None,           identity),
}


def construction_factory(choice: str):
    """Returns (level, type, link) from a string identifier in config."""
    key = str(choice).lower()

    if key not in CONSTRUCTIONS:
        raise ValueError(
            f"Unknown construction {key!r}. Available: {sorted(CONSTRUCTIONS)}"
        )

    return CONSTRUCTIONS[key]
