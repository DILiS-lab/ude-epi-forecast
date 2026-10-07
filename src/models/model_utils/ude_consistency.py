"""
UDE interaction consistency rules.

The neural correction  range (its final activation) is depends on
 the object's domain and interaction type.
 this resolves that


NOTE: alpha = 1 currently
- perturbative  f*(1 + alpha*m):  codomain(NN) =  (-1/alpha, inf);
- additive      object + alpha*m:  softplus keeps m >= 0 so the
- replacement   the NN flow/par-> softplus; deriv -> identity.




"""
from omegaconf import OmegaConf


def identity(x):
    """ jax.nn has no identity func"""
    return x


# Named UDE constructions: name -> (interaction_level, interaction_type).
# Only these pairings are meant to be configured; the rest have no name.
# "none" is a pure prior (alpha all zero): nothing is corrected, so it has no
# interaction type, and its level only picks a code path.
CONSTRUCTIONS = {
    "process_perturbative": ("process",   "perturbative"),
    "parameter_additive":   ("parameter", "additive"),
    "derivative_additive":  ("deriv",     "additive"),
    "none":                 ("process",   None),
}


def construction_factory(choice: str) -> tuple:
    """(interaction_level, interaction_type) for a construction name from config."""
    key = str(choice).lower()
    if key not in CONSTRUCTIONS:
        raise ValueError(
            f"Unknown construction {key!r}. Available: {sorted(CONSTRUCTIONS)}"
        )
    return CONSTRUCTIONS[key]


# interaction_level -> object domain class
_LEVEL_DOMAIN = {
    "process":   "positive",
    "parameter": "positive",
    "deriv":     "real",
}

# (domain, interaction_type) -> import path of the final activation
_INTERACTION_ACTIVATION = {
    ("positive", "perturbative"): "src.models.model_utils.ude_consistency.identity", #"jax.nn.tanh",
    ("positive", "additive"):     "jax.nn.softplus",
    ("positive", "replacement"):  "jax.nn.softplus",
    ("real",     "perturbative"): "jax.nn.tanh",
    ("real",     "additive"):     "src.models.model_utils.ude_consistency.identity",
    ("real",     "replacement"):  "src.models.model_utils.ude_consistency.identity",
}


def interaction_activation(level, itype):
    """Import path of the final activation for an (interaction_level, interaction_type)."""
    domain = _LEVEL_DOMAIN[str(level).lower()]
    return _INTERACTION_ACTIVATION[(domain, str(itype).lower())]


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


def register_interaction_resolvers():
    """Register UDE-consistency resolvers with OmegaConf (call once at startup)."""
    OmegaConf.register_new_resolver(
        "interaction_activation", interaction_activation, replace=True,
    )
