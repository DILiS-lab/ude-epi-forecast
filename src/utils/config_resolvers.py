"""
This module contains a collection of custom OmegaConf config resolvers

Used to be in the runner but have been moved here for a modular pipeline
"""
from omegaconf import OmegaConf

def register_config_resolvers()-> None:
    """
    Register custom OmegaConf resolvers for the configs.
    Call once before a config is composed or loaded; calling again is harmless (replace=True).
    """
    OmegaConf.register_new_resolver("add", lambda x, y: x + y, replace=True)
    OmegaConf.register_new_resolver("sub", lambda x, y: x - y, replace=True)
    OmegaConf.register_new_resolver("multi", lambda x, y: x * y, replace=True)
    OmegaConf.register_new_resolver("div", lambda x, y: x / y, replace=True)

    # string equality, e.g. for a kinetic parameter's trainable flag comparing
    # itself against a single sweep_trainable_param override
    # (configs/presets/trainable_param_scan.yaml)
    OmegaConf.register_new_resolver("eq", lambda a, b: a == b, replace=True)


    # nn_in_size: number of inputs to the correction network,
    # worked out from; autonomous, nn_input_mode and latent_dim :
    #   autonomous = true      -> z only   -> latent_dim       (any mode)
    #   nn_input_mode = "time" -> t only   -> 1
    #   otherwise              -> t and z  -> latent_dim + 1   (full_state, normalized_state)
    # Without the resolver, mlp.in_size would have to be changed by hand
    # whenever either setting is overridden

    OmegaConf.register_new_resolver(
        "nn_in_size",
        lambda autonomous, mode, latent_dim: (
            latent_dim if autonomous else (1 if mode == "time" else latent_dim + 1)
        ),
        replace=True,
    )
