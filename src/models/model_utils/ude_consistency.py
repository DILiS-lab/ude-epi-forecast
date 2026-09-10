"""
UDE interaction consistency rules.

The neural correction  range (its final activation) is depends on
 the object's domain and interaction type.
 this resolves that


NOTE: alpha = 1 currently
- perturbative  f*(1 + alpha*m):  codomain(NN) =  (-1/alpha, inf);
- gating        object*m: softplus keeps m >= 0 so the sign is preserved.
- additive      object + alpha*m:  softplus keeps m >= 0 so the
- replacement   the NN flow/par-> softplus; deriv -> identity.




Probably will put stuff like

- alpha > 1 , e.g. for SEIR alpha(t) propto S(t)*I(t)*\beta
- scale NN_output for additive corrections?
- NN init

"""
from omegaconf import OmegaConf


def identity(x):
    """ jax.nn has no identity func"""
    return x


# interaction_level -> object domain class
_LEVEL_DOMAIN = {
    "flow":      "positive",
    "parameter": "positive",
    "deriv":     "real",
}

# (domain, interaction_type) -> import path of the final activation
_INTERACTION_ACTIVATION = {
    ("positive", "perturbative"): "src.models.model_utils.ude_consistency.identity", #"jax.nn.tanh",
    ("positive", "gating"):       "jax.nn.softplus",
    ("positive", "additive"):     "jax.nn.softplus",
    ("positive", "replacement"):  "jax.nn.softplus",
    ("real",     "perturbative"): "jax.nn.tanh",
    ("real",     "gating"):       "jax.nn.softplus",
    ("real",     "additive"):     "src.models.model_utils.ude_consistency.identity",
    ("real",     "replacement"):  "src.models.model_utils.ude_consistency.identity",
}


def interaction_activation(level, itype):
    """Import path of the final activation for an (interaction_level, interaction_type)."""
    domain = _LEVEL_DOMAIN[str(level).lower()]
    return _INTERACTION_ACTIVATION[(domain, str(itype).lower())]


def check_kinetic_params_not_corrected_and_trainable(prior, interaction_level, active_idx):
    """
    A kinetic parameter the NN is correcting (interaction_level='parameter') must not
    also be independently trainable -- otherwise the mechanistic rate and the NN
    correction both explain the same signal, and neither is identifiable alone.
    """
    if str(interaction_level).lower() != "parameter":
        return
    names = prior.kinetic_parameter_names
    for i in active_idx:
        kp = getattr(prior, names[i])
        if kp.trainable:
            raise ValueError(
                f"kinetic parameter '{names[i]}' is both NN-corrected "
                f"(interaction_level='parameter') and trainable=True -- "
                f"set trainable=false for it in the prior config."
            )


def register_interaction_resolvers():
    """Register UDE-consistency resolvers with OmegaConf (call once at startup)."""
    OmegaConf.register_new_resolver(
        "interaction_activation", interaction_activation, replace=True,
    )
