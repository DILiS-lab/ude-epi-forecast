"""
UDE interaction consistency rules; based on theory work we focus on a small set
of named constructions, and instead of final activation functions we use a link
applied in UDE.interaction, resolved by a factory rather than an OmegaConf
resolver.

Each construction is (interaction_level, interaction_type, link, link_inv).

The physical constraint is on the CORRECTED object, not on the network's output.
Where the two coincide the link alone is enough; where they do not, the
correction is applied in an unconstrained coordinate and mapped back:

- perturbative  obj*(1 + alpha*link(u)).  link = expm1, so at alpha = 1 this is
                obj*exp(u): positive for any u, and exactly obj at u = 0.
                NOTE the positivity here holds at alpha = 1 only --
                1 + 2*expm1(-1) = -0.264.
- additive      link(link_inv(obj) + alpha*u).  The correction is added in the
                coordinate where obj is unconstrained, then mapped back, so the
                result is admissible by construction AND u = 0 returns obj
                exactly. For a positive object link/link_inv are
                softplus/softplus_inv; for a real one (deriv level) both are the
                identity, which reduces to plain obj + alpha*u.
- replacement   link(u).  obj is discarded, so there is nothing to invert;
                softplus keeps the replacement non-negative.

alpha selects which indices are corrected. It scales the correction for
perturbative and additive; a replacement has no prior object to scale against.
"""

from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp


def identity(x):
    """ jax.nn has no identity func"""
    return x


class Link(NamedTuple):
    """
    The map between the coordinate a correction is applied in and the one the
    object lives in.

    `forward` is what perturbative and replacement apply to the network output.
    `inverse` is what additive needs to move the object into the coordinate
    where it is unconstrained. Keeping them together means a construction can
    never carry a forward map without the inverse that matches it.
    """
    forward: Callable
    inverse: Callable


POSITIVE = Link(jax.nn.softplus, lambda y: softplus_inv(y))
REAL     = Link(identity, identity)
EXPM1    = Link(jnp.expm1, None)   # perturbative: obj*(1 + a*expm1(u)), no inverse needed


def softplus_inv(y):
    """
    Inverse of jax.nn.softplus: maps (0, inf) onto the whole real line.

    softplus_inv(softplus(x)) == x, so applying a correction in this coordinate
    and mapping back with softplus keeps the result strictly positive while
    leaving a zero correction exactly neutral.

    Written as y + log(-expm1(-y)) rather than log(exp(y) - 1) so it does not
    overflow for large y, where it tends to y.
    """
    return y + jnp.log(-jnp.expm1(-y))


# Smoothness of each link, since well-posedness (Picard-Lindeloef) only needs the
# realised right-hand side Lipschitz, but the gradient chain rule through the
# solver needs it differentiable, and the framework's own f is stated C^1. All
# four in use are C^inf, so nothing here is the weak link:
#   identity      - C^inf
#   jnp.expm1     - exp(x) - 1, entire/C^inf everywhere
#   jax.nn.softplus - log(1 + exp(x)), C^inf everywhere
#   softplus_inv  - inverse of a C^inf diffeomorphism R -> (0, inf) with nonvanishing
#                   derivative (softplus' = sigmoid > 0 always), so C^inf on (0, inf)
#                   by the inverse function theorem
# Any future link must stay at least C^1. Piecewise-linear activations (relu,
# leaky_relu, relu6, hard_*) are excluded on this basis, not just by convention.

# None is for pure ODE.
# link_inv is only meaningful for `additive`: perturbative applies the link to
# the network output, and replacement discards the object entirely.
CONSTRUCTIONS = {
    "process_perturbative":   ("process",   "perturbative", jnp.expm1,       None),
    "parameter_perturbative": ("parameter", "perturbative", jnp.expm1,       None),
    "parameter_additive":     ("parameter", "additive",     jax.nn.softplus, softplus_inv),
    "process_replacement":    ("process",   "replacement",  jax.nn.softplus, None),
    "derivative_additive":    ("deriv",     "additive",     identity,        identity),
    "none":                   ("process",   None,           identity,        None), # pure ODE
}


def construction_factory(choice: str):
    """Returns (level, type, link, link_inv) from a string identifier in config."""
    key = str(choice).lower()

    if key not in CONSTRUCTIONS:
        raise ValueError(
            f"Unknown construction {key!r}. Available: {sorted(CONSTRUCTIONS)}"
        )

    return CONSTRUCTIONS[key]


def active_corrections(alpha, interaction_level, interaction_type):
    """
    (active_alpha, active_idx) from the config's alpha list: 0 means "do not
    correct this object", any other entry marks it as corrected.

    process_perturbative's f*(1 + alpha*expm1(u)) stays non-negative only at
    alpha = 1: 1 + 2*expm1(-1) = -0.264. alpha is a 1/0 selector, so anything
    else is refused rather than let a process go negative mid-training.
    """
    alpha = tuple(float(a) for a in alpha)
    active_idx = tuple(i for i, a in enumerate(alpha) if abs(a) > 1e-12)
    active_alpha = tuple(alpha[i] for i in active_idx)

    if interaction_level == "process" and interaction_type == "perturbative":
        not_one = [a for a in active_alpha if a != 1.0]
        if not_one:
            raise ValueError(
                f"process_perturbative needs alpha entries of 0 or 1 (a selector), "
                f"got {not_one}: other values let a corrected process go negative."
            )
    return active_alpha, active_idx


def check_kinetic_params_not_corrected_and_trainable(prior, interaction_level, active_idx):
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
