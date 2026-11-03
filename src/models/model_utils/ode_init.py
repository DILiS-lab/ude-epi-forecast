"""
ODE initialisation: what a run's ODE starts from, and the record of it.

Options, configs/ode_init/, chosen by ode_init.method:
    fixed_initial_value          - one run; every kinetic parameter starts at its value (default)
    multistart_random            - n_starts runs; independent draws, one row per run
    multistart_latin_hyper_cube  - n_starts runs; Latin hypercube, one row per run

The record of the starts, written for every multistart:
    ode_init_<prior>.csv  - row, then every kinetic parameter in yaml order (numbers only)
    ode_init_<prior>.json - how the table was made: method, seed, per parameter why it starts
                            where it does, and the u table
Multistarts write it once, into the sweep folder, before any job
(WriteOdeInitTable in src/utils/hydra_callbacks.py).

build_ode_init gives a run its start, passed to build_model as ode_start: for a multistart, the
job's row of that table; for fixed_initial_value, {} (the model keeps the yaml values). The config
is never changed: the start goes into the prior's instantiate as an override (src/models/ude.py).
model_kinetic_start reads the start back off the built model, for run_info.json.

A single random start: ode_init=multistart_random ode_init.n_starts=1 (a one-job multirun),
or random_init: true on the parameter.

Samplers and sampled_parameters: src/models/model_utils/initialisation_samplers.py
"""
from __future__ import annotations
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
# 3rd party
import jax
import numpy as np
import pandas as pd
from jaxtyping import Array, Float
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
# local
from src.models.model_utils.initialisation_samplers import KINETIC_PARAMETER_TARGET


def build_ode_init(cfg: DictConfig) -> dict[str, float]:
    """
    This run's ODE start, to pass to build_model as ode_start.

    multistart_*         - the job's row (ode_init.row) of the table the callback wrote into the
                           sweep folder, as {parameter: start}, every kinetic parameter
    fixed_initial_value  - {}: nothing to override, the model keeps the yaml values

    Returns:
        ode_start - kinetic parameter name -> start value; {} when the yaml values are the start

    Args:
        cfg - the run's config (a job's config, with its own ode_init.row)
    """
    method = cfg.ode_init.method
    if method == "fixed_initial_value":
        return {}
    if method not in ("multistart_random", "multistart_latin_hyper_cube"):
        raise ValueError(f"Unknown ode_init.method {method}")

    # the table the callback wrote before the jobs: sweep folder / ode_init_<prior>.csv
    prior_name = HydraConfig.get().runtime.choices.priors
    table_path = Path(HydraConfig.get().sweep.dir) / f"ode_init_{prior_name}.csv"
    table = pd.read_csv(table_path, index_col="row")

    # the table must be for this run's prior: one column per kinetic parameter, yaml order
    kinetic_names = [name for name, block in cfg.priors.prior.items()
                     if isinstance(block, Mapping) and block.get("_target_") == KINETIC_PARAMETER_TARGET]
    if list(table.columns) != kinetic_names:
        raise ValueError(
            f"{table_path} has columns {list(table.columns)}, "
            f"but this run's kinetic parameters are {kinetic_names}"
        )

    # this job's row; float() so the values are plain numbers
    row = cfg.ode_init.row
    return {name: float(table.loc[row, name]) for name in table.columns}


def model_kinetic_start(model) -> dict[str, float]:
    """
    The kinetic parameters a built model starts from, read off the model itself (before training).
    Recorded in run_info.json, so a run's actual start can be checked against its table row.

    Returns:
        start - kinetic parameter name -> value; {} for a model without an ODE prior (MlpNode)

    Args:
        model - the model from build_model
    """
    prior = getattr(model, "prior", None)
    if prior is None:
        return {}
    return {name: float(value) for name, value in prior.kinetic_parameters.items()}


def ode_init_info(*,
                  prior_cfg: Mapping[str, Any],
                  prior_name: str,
                  method: str,
                  ode_init_seed: int,
                  n_starts: int,
                  hold_fixed: Sequence[str],
                  sampled_params: Sequence[str],
                  u_table: Float[Array, "n_starts n_params"]) -> dict:
    """
    How a table of starts was made: the content of ode_init_<prior>.json.

    Every kinetic parameter (the csv's columns, yaml order) gets its bounds, value, start_dist
    and why it starts where it does:
        sampled       - drawn: one of sampled_params
        not_trainable - constant at its value
        no_start_dist - trainable, but the yaml gives no start_dist: starts at its value
        hold_fixed    - samplable, held at its value this run (ode_init.hold_fixed)

    Returns:
        info - plain python dict (json can't take config objects or arrays)

    Args:
        prior_cfg      - the prior block of the config, cfg.priors.prior
        prior_name     - the prior's config file name, hydra.runtime.choices.priors
        method         - ode_init.method
        ode_init_seed  - ode_init.ode_init_seed
        n_starts       - number of rows of the table
        hold_fixed     - ode_init.hold_fixed
        sampled_params - names of the sampled parameters, column order of u_table
        u_table        - (n_starts, len(sampled_params)) u of the sampled parameters
    """
    parameters = {}
    for name, block in prior_cfg.items():
        # only kinetic parameter blocks; skips the prior's own _target_ and _recursive_
        if not (isinstance(block, Mapping) and block.get("_target_") == KINETIC_PARAMETER_TARGET):
            continue
        trainable = bool(block.get("trainable", False))
        start_dist = block.get("start_dist")

        # why this parameter starts where it does
        if name in sampled_params:
            start = "sampled"
        elif not trainable:
            start = "not_trainable"
        elif start_dist is None:
            start = "no_start_dist"
        else:
            start = "hold_fixed"

        parameters[name] = {
            "trainable": trainable,
            "start": start,
            "lower": float(block.lower),
            "upper": float(block.upper),
            "value": None if block.get("value") is None else float(block.value), # none for random init
            # config block -> plain dict
            "start_dist": None if start_dist is None else OmegaConf.to_container(start_dist),
        }

    return {
        "prior": prior_name,
        "method": method,
        "ode_init_seed": int(ode_init_seed),
        "n_starts": int(n_starts),
        "hold_fixed": list(hold_fixed),
        "jax_version": jax.__version__,     # the seed only rebuilds the shuffle with the same JAX
        "parameters": parameters,
        # u of each sampled parameter, one entry per run (the csv's row order);
        # for the Latin hypercube, run k's bin is floor(u * n_starts)
        "u": {name: np.asarray(u_table[:, param_idx]).tolist()
              for param_idx, name in enumerate(sampled_params)},
    }


def write_ode_init_record(save_dir: str | Path,
                          prior_name: str,
                          columns: Mapping[str, Any],
                          info: Mapping[str, Any]) -> tuple[Path, Path]:
    """
    Write the record of the starts: ode_init_<prior>.csv and ode_init_<prior>.json.

    Returns:
        csv_path  - save_dir / ode_init_<prior>.csv: row, then one column per kinetic parameter
        json_path - save_dir / ode_init_<prior>.json: info

    Args:
        save_dir   - the sweep folder
        prior_name - the prior's config file name, hydra.runtime.choices.priors
        columns    - every kinetic parameter in yaml order -> its start in every run
        info       - from ode_init_info
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_dir / f"ode_init_{prior_name}.csv"
    pd.DataFrame(columns).to_csv(csv_path, index_label="row")

    json_path = save_dir / f"ode_init_{prior_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    return csv_path, json_path
