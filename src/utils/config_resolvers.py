"""
This module contains a collection of custom OmegaConf resolvers

They used to be in the runner but have been moved here for a more modular/compartmentalised
pipeline
"""

from omegaconf import DictConfig, OmegaConf

def register_config_resolvers():
    """
    """
    # for configs, specifically good for NCDEs e.g. hidden_dim + control_dim
    OmegaConf.register_new_resolver("multi", lambda x, y: x * y, replace=True)

    # string equality, e.g. for a kinetic parameter's trainable flag comparing
    # itself against a single sweep_trainable_param override (configs/presets/trainable_param_scan.yaml)
    OmegaConf.register_new_resolver("eq", lambda a, b: a == b, replace=True)


    # correction MLP's in_size depends on autonomous and nn_input_mode:
    # autonomous=True drops t entirely (make_nn_input returns z alone, in_size=
    # latent_dim, regardless of mode); else "time" drops z entirely (in_size=1);
    # else (full_state/normalized_state) keeps the latent_dim+1 shape. Without this,
    # overriding either field alone silently mismatches mlp.in_size and crashes
    # with a raw dot_general shape error at first call.
    OmegaConf.register_new_resolver(
        "nn_in_size",
        lambda autonomous, mode, latent_dim: (
            latent_dim if autonomous else (1 if mode == "time" else latent_dim + 1)
        ),
        replace=True,
    )
