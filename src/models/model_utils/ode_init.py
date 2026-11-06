"""
ODE initialisation: what a run's ODE starts from, and the record of it.

Options, configs/ode_init/, chosen by ode_init.method:
    fixed_initial_value          - one run; every kinetic parameter starts at its value (default)
    multistart_random            - n_starts runs; independent draws, one row per run
    multistart_latin_hyper_cube  - n_starts runs; Latin hypercube, one row per run

The table of starts, written for every multistart:
    ode_init_<prior>.csv  - row, then every kinetic parameter in yaml order (numbers only)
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
from collections.abc import Mapping
from pathlib import Path
from typing import Any
# 3rd party
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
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


def write_ode_init_record(save_dir: str | Path,
                          prior_name: str,
                          columns: Mapping[str, Any]) -> Path:
    """
    Write the table of starts: ode_init_<prior>.csv.

    Returns:
        csv_path - save_dir / ode_init_<prior>.csv: row, then one column per kinetic parameter

    Args:
        save_dir   - the sweep folder
        prior_name - the prior's config file name, hydra.runtime.choices.priors
        columns    - every kinetic parameter in yaml order -> its start in every run
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_dir / f"ode_init_{prior_name}.csv"
    pd.DataFrame(columns).to_csv(csv_path, index_label="row")

    return csv_path
