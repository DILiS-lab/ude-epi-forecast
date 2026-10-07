"""
UDE interaction consistency rules.

A UDE config names its construction (e.g. `construction: process_perturbative`);
the construction fixes the interaction level and type.

The physical constraint is on the CORRECTED object, so each construction also
fixes a link, applied in UDE.interaction to the NN's raw output u.
NOTE NN must not have a final activation, see theory notes

- perturbative  x * (1 +  expm1(u)).
                positive for any u, and exactly x at u = 0.
- additive      link(link_inv(x) + alpha * u).
                The correction is added where x
                is unconstrained and mapped back, so the result is admissible
                for any u and exactly x at u = 0.
                Parameters use softplus / softplus_inv (positive);
                derivatives use the identity (trivial link function), which
                reduces to x + alpha * u.
- replacement   softplus(u).  x is discarded; softplus keeps the replaced
                process non-negative.
"""
import jax
import jax.numpy as jnp


def identity(x):
    """ jax.nn has no identity func.
    this is made for consistency across constructions"""
    return x


def softplus_inv(y):
    """
    Inverse of jax.nn.softplus: maps (0, inf) onto the whole real line, so
    softplus(softplus_inv(y) + c) stays positive for any c and is exactly y at c = 0.
    Adding the network's raw output straight to beta could push it below zero.
    softplus inv and softplus prevents.

    Written as y + log(-expm1(-y)) rather than log(exp(y) - 1) so it does not
    overflow for large y, where it tends to y.
    """
    return y + jnp.log(-jnp.expm1(-y))


# Named UDE constructions: name -> (interaction_level, interaction_type).
# "none" is a pure prior, its level only picks a code path.
CONSTRUCTIONS = {
    "process_perturbative":   ("process",   "perturbative"),
    "process_replacement":    ("process",   "replacement"),
    "parameter_perturbative": ("parameter", "perturbative"),
    "parameter_additive":     ("parameter", "additive"),
    "derivative_additive":    ("deriv",     "additive"),
    "none":                   ("process",   None),  # process is a dummy here
}

# construction name -> (link, link_inv). link_inv is only used by additive
# constructions; perturbative applies the link to u, replacement discards x.
LINKS = {
    "process_perturbative":   (jnp.expm1,       None),
    "process_replacement":    (jax.nn.softplus, None),
    "parameter_perturbative": (jnp.expm1,       None),
    "parameter_additive":     (jax.nn.softplus, softplus_inv),
    "derivative_additive":    (identity,        identity),
    "none":                   (identity,        None),
}


def construction_factory(choice: str) -> tuple:
    """(interaction_level, interaction_type) for a construction name from config."""
    key = str(choice).lower()
    if key not in CONSTRUCTIONS:
        raise ValueError(
            f"Unknown construction {key!r}. Available: {sorted(CONSTRUCTIONS)}"
        )
    return CONSTRUCTIONS[key]



def check_kinetic_params_not_corrected_and_trainable(prior,
                                                    interaction_level:str,
                                                    active_idx:tuple[int, ...],
                                                    )-> None:
    """
    A kinetic parameter the NN is correcting (interaction_level='parameter') should not
    also be independently trainable -- otherwise the mechanistic rate and the NN
    correction are not identifiable alone.
    """
    if str(interaction_level).lower() != "parameter":
        return
    names = prior.kinetic_parameter_names
    for i in active_idx:
        kp = getattr(prior, names[i])
        if kp.trainable:
            print("Warning")
            print("-" * 30)
            print(
                f"kinetic parameter '{names[i]}' has NN-correction "
                f"(interaction_level='parameter') and trainable=True. "
                f" not uniquely identifable. "
            )
