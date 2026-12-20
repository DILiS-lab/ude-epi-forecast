"""
Module to handle model construction
must be a separate module for loading trained models later

when we later incorporate non-equinox models, this can be generalised into a factory
"""
import copy
import jax
import equinox as eqx
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from src.data.data_structures import ExpData
from src.models.model_utils.observation_models import ObservationModel

# folded into the run's key for the observation model, so adding one leaves every other draw
# (z0, kinetic parameters, network weights) of a seed unchanged
NOISE_KEY_SALT = 82


def build_model(cfg:DictConfig,
                exp_data: ExpData,
                key: jax.Array,
                z0_start: dict[str, float] | None = None,
                kinetic_start: dict[str, float] = None,
                )-> eqx.Module:
    """
    Build an (untrained) Equinox model of this framework (UDE, pure prior, NODE, NN)

    Args:
    cfg: full config
    exp_data : training data, forecast data, N, t_scale
    key: for z0 & kinetic parameters RNG initialisation
    kinetic_start: kinetic parameter name -> start value, from build_ode_init
               (src/models/model_utils/ode_init.py)
    z0_start: kinetic parameter name -> start value, from build_ode_init
                   (src/models/model_utils/ode_init.py); None or {} keeps the yaml values

    Returns:
    model : assembled equinox model

    model_input (the training data) is passed for the initial-condition constructor.
    Two steps because Hydra converts objects passed as instantiate kwargs into
    DictConfig -- target_scaler would arrive as a DictConfig, not the real scaler.
    """
    model_ctor = instantiate(cfg.architecture.model,  _partial_=True)
    z0_cfg = resolve_obs_keywords(cfg, exp_data)
    noise = build_observation_model(cfg, key, data_scale=float(exp_data.training.y.max()))

    model = model_ctor(
            key=key,
            model_input=exp_data.training,
            t_scale=float(exp_data.t_scale),
            target_scaler=exp_data.target_scaler,
            N_model=float(exp_data.N_scaled),
            kinetic_start=kinetic_start,
            z0_start = z0_start,
            noise=noise,
            **({} if z0_cfg is None else {"z0_cfg": z0_cfg}),
        )

    return model


def resolve_obs_keywords(cfg: DictConfig, exp_data: ExpData) -> DictConfig | None:
    """
    Replace the data keywords in the z0 config block by numbers from the training data, in people:
        value: first_obs -> the first training observation y[0]
        scale: max_obs   -> the training maximum (the step size of an unbounded start)

    Returns:
        z0_cfg - copy of architecture.model.z0_cfg with the keywords filled in,
                 None if there is no keyword (the model then reads its own z0_cfg)

    Args:
        cfg      - full config
        exp_data - training data; y is in model units, so it goes back through the target
                   scaler: people = y * y_scale (y[0]: 33 = 0.006 * 5487, max: 5487 = 1 * 5487
                   on covid_counts_max)

    Raises:
        ValueError - a keyword on a model that isn't a NODE
                     (only the NODE's single state is observed)
    """
    z0_cfg = OmegaConf.select(cfg, "architecture.model.z0_cfg", default=None)
    if z0_cfg is None:
        return None
    first_obs = [name for name, entry in z0_cfg.items() if entry.get("value") == "first_obs"]
    max_obs = [name for name, entry in z0_cfg.items() if entry.get("scale") == "max_obs"]
    if not first_obs and not max_obs:
        return None
    if cfg.architecture.family != "node":
        raise ValueError(f"value: first_obs and scale: max_obs are only for a NODE "
                         f"(one observed state), got family={cfg.architecture.family}, "
                         f"entries {first_obs + max_obs}")
    y_people = exp_data.target_scaler.inverse_transform(exp_data.training.y.ravel())
    z0_cfg = copy.deepcopy(z0_cfg)
    for name in first_obs:
        z0_cfg[name]["value"] = float(y_people[0])
    for name in max_obs:
        z0_cfg[name]["scale"] = float(y_people.max())
    return z0_cfg


def build_observation_model(cfg: DictConfig,
                            key: jax.Array,
                            data_scale: float = 1.0,
                            ) -> ObservationModel | None:
    """
    The observation (noise) model from the `noise` config group (configs/noise/), if one is selected.

    Returns:
        noise - an ObservationModel, or None without a `noise` block (point-prediction training)

    Args:
        cfg        - full config
        key        - the run's key; the noise model gets fold_in(key, NOISE_KEY_SALT)
        data_scale - the training maximum in model units (~1 with max scaling, the largest count
                     without). Noise parameters with units (sigma) are given as a fraction of it,
                     so the same config value fits any y scaling and dataset

    Raises:
        ValueError - a counts-only observation model (negative binomial) on fraction data
    """
    noise_cfg = OmegaConf.select(cfg, "noise", default=None)
    if not noise_cfg:
        return None
    noise = instantiate(noise_cfg, key=jax.random.fold_in(key, NOISE_KEY_SALT),
                        data_scale=data_scale)
    space = str(OmegaConf.select(cfg, "data.modelling_space.observation_space", default="counts"))
    if noise.requires_counts and space.lower() != "counts":
        raise ValueError(f"noise={noise.family} is only defined on counts, "
                         f"got data.modelling_space.observation_space={space}")
    return noise
