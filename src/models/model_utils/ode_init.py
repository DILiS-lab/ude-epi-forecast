"""
ODE initialisation: what a run's ODE starts from.

Options, configs/ode_init/, chosen by ode_init.method:
    fixed_initial_value  - one run; every kinetic parameter starts at its value (default)

build_ode_init gives a run its start, passed to build_model as ode_start; for
fixed_initial_value it is {} (the model keeps the yaml values). The config is never changed:
the start goes into the prior's instantiate as an override (src/models/ude.py).
model_kinetic_start reads the start back off the built model, for run_info.json.

A single random start: random_init: true on the parameter.
"""
from __future__ import annotations
# 3rd party
from omegaconf import DictConfig


def build_ode_init(cfg: DictConfig) -> dict[str, float]:
    """
    This run's ODE start, to pass to build_model as ode_start.

    fixed_initial_value  - {}: nothing to override, the model keeps the yaml values

    Returns:
        ode_start - kinetic parameter name -> start value; {} when the yaml values are the start

    Args:
        cfg - the run's config
    """
    method = cfg.ode_init.method
    if method == "fixed_initial_value":
        return {}
    raise ValueError(f"Unknown ode_init.method {method}")


def model_kinetic_start(model) -> dict[str, float]:
    """
    The kinetic parameters a built model starts from, read off the model itself (before training).
    Recorded in run_info.json, so a run's actual start can be checked.

    Returns:
        start - kinetic parameter name -> value; {} for a model without an ODE prior (MlpNode)

    Args:
        model - the model from build_model
    """
    prior = getattr(model, "prior", None)
    if prior is None:
        return {}
    return {name: float(value) for name, value in prior.kinetic_parameters.items()}
