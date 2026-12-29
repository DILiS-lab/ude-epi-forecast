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

Kinetic parameters (both parameter constructions) are corrected as
link(link_inv(p) + alpha * u) with a link built from that parameter's own
(lower, upper), so the corrected parameter stays inside its config bounds:
- parameter_perturbative  logit link,         L + (U - L) * sigmoid(x)
- parameter_additive      two-sided softplus,  L + softplus(x) - softplus(x - (U - L))
With L = 0 and U -> inf they reduce to p * exp(u) and softplus(softplus_inv(p) + u).
"""
import dataclasses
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


@dataclasses.dataclass(frozen=True)
class _BoundedLink:
    """
    A link (or its inverse) between the real line and (lower, upper), as a frozen dataclass
    rather than a closure. Links end up in the static part of the model, and static fields must
    compare by value: two links with the same bounds are equal, so the models of different
    starts share one static structure and one compiled program (a closure is only equal to
    itself, so every start would compile again).
    """
    lower: float
    upper: float


class _LogitLink(_BoundedLink):
    """lower + (upper - lower) * sigmoid(x)"""
    def __call__(self, x):
        width = self.upper - self.lower
        return self.lower + width * jax.nn.sigmoid(x)


class _LogitLinkInv(_BoundedLink):
    """log(p - lower) - log(upper - p)"""
    def __call__(self, p):
        return jnp.log(p - self.lower) - jnp.log(self.upper - p)


class _TwoSidedSoftplusLink(_BoundedLink):
    """lower + softplus(x) - softplus(x - (upper - lower))"""
    def __call__(self, x):
        width = self.upper - self.lower
        return self.lower + jax.nn.softplus(x) - jax.nn.softplus(x - width)


class _TwoSidedSoftplusLinkInv(_BoundedLink):
    """softplus_inv(p - lower) - log(-expm1((p - lower) - (upper - lower)))"""
    def __call__(self, p):
        width = self.upper - self.lower
        s = p - self.lower
        return softplus_inv(s) - jnp.log(-jnp.expm1(s - width))


def logit_link(lower: float, upper: float) -> tuple:
    """
    (link, link_inv) between the real line and (lower, upper):
        link(x)     = lower + (upper - lower) * sigmoid(x)
        link_inv(p) = log(p - lower) - log(upper - p)
    Adding u in this coordinate changes the odds (p - L) / (U - p) by a factor exp(u).
    """
    return _LogitLink(lower, upper), _LogitLinkInv(lower, upper)


def two_sided_softplus_link(lower: float, upper: float) -> tuple:
    """
    (link, link_inv) between the real line and (lower, upper):
        link(x)     = lower + softplus(x) - softplus(x - (upper - lower))
        link_inv(p) = softplus_inv(p - lower) - log(-expm1((p - lower) - (upper - lower)))
    Away from both bounds, adding u here changes p by about u.
    """
    return _TwoSidedSoftplusLink(lower, upper), _TwoSidedSoftplusLinkInv(lower, upper)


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
    "derivative_additive":    (identity,        identity),
    "none":                   (identity,        None),
}

# parameter constructions: name -> builder taking the parameter's (lower, upper)
PARAMETER_LINKS = {
    "parameter_perturbative": logit_link,
    "parameter_additive":     two_sided_softplus_link,
}


def construction_factory(choice: str) -> tuple:
    """(interaction_level, interaction_type) for a construction name from config."""
    key = str(choice).lower()
    if key not in CONSTRUCTIONS:
        raise ValueError(
            f"Unknown construction {key!r}. Available: {sorted(CONSTRUCTIONS)}"
        )
    return CONSTRUCTIONS[key]


def link_name(construction: str) -> str:
    """
    The name of the link a construction applies, for the run's record (run_info.json).

    Returns:
        name - the link function's name, e.g. "expm1", "identity", "logit";
               "none" for a pure prior or a model without a construction (MLP)

    Example:
        link_name("parameter_perturbative") -> "logit"
    """
    key = str(construction).lower()
    if key in PARAMETER_LINKS:
        # builders are named <link>_link
        return PARAMETER_LINKS[key].__name__.removesuffix("_link")
    if key in LINKS and key != "none":
        return LINKS[key][0].__name__
    return "none"


def parameter_links(construction: str, prior, active_idx: tuple[int, ...]) -> tuple:
    """
    One (link, link_inv) per corrected kinetic parameter, in active_idx order,
    each built from that parameter's own (lower, upper). Only for the parameter
    constructions in PARAMETER_LINKS.

    A parameter whose base value sits on a bound has no finite link_inv, so it
    raises here rather than producing an infinite coordinate mid-solve.
    """
    names = prior.kinetic_parameter_names
    links = []
    for i in active_idx:
        kp = getattr(prior, names[i])
        link, link_inv = PARAMETER_LINKS[construction](kp.lower, kp.upper)
        if not bool(jnp.isfinite(link_inv(kp()))):
            raise ValueError(
                f"kinetic parameter '{names[i]}' = {float(kp())} is not strictly inside "
                f"its bounds ({kp.lower}, {kp.upper}), so {construction} cannot correct it."
            )
        links.append((link, link_inv))
    return tuple(links)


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
