"""
UDE interaction consistency rules.

A UDE config names its construction (e.g. `construction: process_perturbative`);
the construction fixes the interaction level and type, so a pairing that is not
in CONSTRUCTIONS cannot be configured.

The neural correction range (its final activation) depends on the object's
domain and the interaction type; interaction_activation resolves it from the
construction name.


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
    "process_perturbative":   ("process",   "perturbative"),
    "process_replacement":    ("process",   "replacement"),
    "parameter_perturbative": ("parameter", "perturbative"),
    "parameter_additive":     ("parameter", "additive"),
    "derivative_additive":    ("deriv",     "additive"),
    "none":                   ("process",   None),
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
    ("real",     "additive"):     "src.models.model_utils.ude_consistency.identity",
}


def interaction_activation(construction):
    """Import path of the final activation for a named construction."""
    level, itype = construction_factory(construction)
    return _INTERACTION_ACTIVATION[(_LEVEL_DOMAIN[level], itype)]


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
