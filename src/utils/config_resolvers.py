"""
This module contains a collection of custom OmegaConf config resolvers

Used to be in the runner but have been moved here for a modular pipeline
"""
from collections.abc import Mapping, Sequence
from omegaconf import OmegaConf


def nn_in_size(autonomous: bool,
               nn_input_mode: Mapping[str, str],
               latent_dim: int,
               periods: Sequence[float] | None = None,
               ) -> int:
    """
    Number of inputs to the correction network. Must equal the length of the
    array make_nn_input (src/models/model_utils/nn_utils.py) builds.

    Returns:
        in_size - the MLP's in_size:
            autonomous       z only                      latent_dim
            otherwise        one per entry of nn_input_mode, except
                             t: fourier (t, sin..., cos...)  1 + 2 * len(periods)

    Args:
        autonomous - if True the network sees z only (the UDE and the NODE refuse it: leave t out instead)
        nn_input_mode - which inputs the network sees, e.g. {t: raw, I: normalized};
            names and options are checked in parse_nn_input_mode
        latent_dim - number of states in z
        periods - Fourier periods, one sin and one cos input each; only read
            for t: fourier. None when the config has no periods key.

    Example:
        nn_in_size(False, {"t": "fourier", "I": "raw"}, 4, [354, 206])  ->  6
    """
    if autonomous:
        return latent_dim

    # this runs before the model is built, so an old name like 'time' has to be caught here too
    if not isinstance(nn_input_mode, Mapping):
        raise ValueError(f"nn_input_mode must be a dict, e.g. {{t: raw}}, got {nn_input_mode!r}")

    in_size = 0
    for name, option in nn_input_mode.items():
        if name == "t" and option == "fourier":
            if periods is None:
                raise ValueError(
                    "nn_input_mode t: fourier needs architecture.model.periods, "
                    "e.g. +architecture.model.periods=[354,206]"
                )
            in_size += 1 + 2 * len(periods)
        else:
            in_size += 1
    return in_size


def multistart_subdir(rows_per_job, job_num) -> str:
    """
    Folder of one job of a multistart sweep (hydra.sweep.subdir in configs/ode_init/multistart_*).

    Returns:
        subdir - str(job_num) for one start per job (the folders as before: one per row);
                 "chunk_<job_num>" for several starts per job, whose rows get their own
                 numbered folders <sweep>/<row>/ (main.py)

    Args:
        rows_per_job - ode_init.rows_per_job
        job_num      - hydra.job.num
    """
    if int(rows_per_job) == 1:
        return str(job_num)
    return f"chunk_{job_num}"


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


    # nn_in_size: number of inputs to the correction network, see nn_in_size above.
    # Without the resolver, mlp.in_size would have to be changed by hand
    # whenever autonomous, nn_input_mode or periods is overridden.
    # periods is optional so configs without it (3 arguments) still work.
    OmegaConf.register_new_resolver("nn_in_size", nn_in_size, replace=True)

    # folder of a multistart job: str(job.num), or chunk_<job.num> with ode_init.rows_per_job > 1
    OmegaConf.register_new_resolver("multistart_subdir", multistart_subdir, replace=True)
