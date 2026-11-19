"""
Module to handle model construction
must be a separate module for loading trained models later

when we later incorporate non-equinox models, this can be generalised into a factory
"""
from typing import Optional
import jax
import equinox as eqx
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from src.data.data_structures import ExpData


def build_model(cfg:DictConfig , exp_data: ExpData, key: jax.Array,
                ode_start: Optional[dict[str, float]] = None)-> eqx.Module:
    """
    Build an (untrained) Equinox model of this framework (UDE, pure prior, NODE, NN)

    Args:
    cfg: full config
    exp_data : training data, forecast data, N, t_scale
    key: for z0 & kinetic parameters RNG initialisation
    ode_start: kinetic parameter name -> start value, from build_ode_init
               (src/models/model_utils/ode_init.py); None or {} keeps the yaml values

    Returns:
    model : assembled equinox model

    model_input (the training data) is passed for the initial-condition constructor.
    Two steps because Hydra converts objects passed as instantiate kwargs into
    DictConfig -- target_scaler would arrive as a DictConfig, not the real scaler.
    """
    model_ctor = instantiate(cfg.architecture.model,  _partial_=True)

    model = model_ctor(
            key=key,
            model_input=exp_data.training,
            t_scale=float(exp_data.t_scale),
            target_scaler=exp_data.target_scaler,
            N_model=float(exp_data.N_scaled),
            ode_start=ode_start,
            # noise model from configs/noise/; None if the run has no noise group
            # (old saved runs, hand-made configs) or noise: none
            noise_cfg=OmegaConf.select(cfg, "noise.wrapper"),
        )

    return model
