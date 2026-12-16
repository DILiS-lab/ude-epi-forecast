"""
ODE initialisation: what a run's ODE starts from, and the record of it.

Options, configs/ode_init/, chosen by ode_init.method:
    fixed_initial_value          - one run; every kinetic para / z0 starts at its value (default)
    multistart_random            - n_starts runs; independent draws, one row per run
    multistart_latin_hyper_cube  - n_starts runs; Latin hypercube, one row per run
    multistart_seeds             - n_starts runs; no table, the rows differ only in their run key
                                   (models without an ODE prior, e.g. an LSTM ensemble)

The record of the starts, written for every table multistart (not multistart_seeds):
    ode_init_<prior>.csv  - row, then every kinetic para, then every z0 entry as z0.<name>,
                            each in yaml order (numbers only)
    ode_init_<prior>.json - how the table was made: method, seed, per parameter why it starts
                            where it does, and the u table
Multistarts write it once, into the sweep folder, before any job
(WriteOdeInitTable in src/utils/hydra_callbacks.py).

build_ode_init gives an individual run its start, as two dicts passed to build_model:
    kinetic_start - kinetic parameter name -> start; goes to the prior (src/models/ude.py)
    z0_start      - compartment name -> start (E, not z0.E); goes to the z0 entries (BaseODE)
for a multistart, the job's row of that table; for fixed_initial_value, both {} (the model keeps
the yaml values). The config is never changed: each start goes into an instantiate as an override.
model_ode_start reads the start back off the built model, for run_info.json.
run_key gives each multistart row its own random key, so the rows' network weights differ too.

A single random start: ode_init=multistart_random ode_init.n_starts=1 (a one-job multirun),
or random_init: true on the parameter.
z0 = initial conditions

multistart table is made upon starting multirun
WriteOdeInitTable(Callback) : src/utils/hydra_callbacks.py
Samplers and sampled_parameters: src/models/model_utils/initialisation_samplers.py

## List of functions (in file order)

1) _kinetic_blocks - the kinetic parameter blocks of a prior config
2) _initial_condition_blocks - the IntegrationInitialCondition entries of a z0 block
3) build_ode_init - this run's start: kinetic_start, z0_start

4) run_key - this run's JAX key (a different key per multistart row)
5) model_ode_start - the start read back off a built model (run_info.json)
6) ode_init_info - content of ode_init_<prior>.json
7) write_ode_init_record - writes ode_init_<prior>.csv and .json
"""
from __future__ import annotations
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
# 3rd party
import numpy as np
import pandas as pd
import jax
import equinox as eqx
from jaxtyping import Array, Float
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
# local
from src.models.model_utils.initialisation_samplers import KINETIC_PARAMETER_TARGET, INITIAL_CONDITION_TARGET
from src.models.model_utils.initial_integration_condition import IntegrationInitialCondition

# the ode_init.method values that run one job per row of a table of starts
MULTISTART_METHODS = ("multistart_random", "multistart_latin_hyper_cube")
# the ode_init.method values that run one job per row without a table: rows differ only in their key
SEED_METHODS = ("multistart_seeds",)

# fixed number folded into a multistart's run key before the row; keeps run keys apart from
# the starts-table keys (PRNGKey(ode_init_seed)) when experiments.seed == ode_init_seed
RUN_KEY_SALT = 1234


def _kinetic_blocks(prior_cfg: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """
    The kinetic parameter blocks of a prior config, in yaml order.

    Returns:
        (name, block) pairs, e.g. ("beta", cfg.priors.prior.beta); skips the prior's own
        _target_ and _recursive_

    Args:
        prior_cfg - the prior block of the config, cfg.priors.prior
    """
    for name, block in prior_cfg.items():
        if isinstance(block, Mapping) and block.get("_target_") == KINETIC_PARAMETER_TARGET:
            yield name, block


def _initial_condition_blocks(z0_cfg: Mapping[str, Any] | None) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """
    The IntegrationInitialCondition entries of a z0 block, in yaml order.
    MassConservation (e.g. S) is skipped: it has no start of its own and no table column.

    Returns:
        (name, block) pairs, e.g. ("E", cfg.priors.z0.E); none on the old z0 path (z0_cfg None)

    Args:
        z0_cfg - the z0 block of the config, cfg.priors.z0; None on the old z0 path
                 (init_strategy + z0_constraint), whose priors have no z0 block
    """
    if z0_cfg is None:
        return
    for name, block in z0_cfg.items():
        if isinstance(block, Mapping) and block.get("_target_") == INITIAL_CONDITION_TARGET:
            yield name, block


def build_ode_init(cfg: DictConfig) -> tuple[dict[str, float], dict[str, float]]:
    """
    This run's ODE start, to pass to build_model as kinetic_start and z0_start.

    multistart_random / multistart_latin_hyper_cube
                         - the job's row (ode_init.row) of the table the callback wrote into the
                           sweep folder: every kinetic parameter and every z0 entry
    fixed_initial_value, multistart_seeds
                         - {}, {}: nothing to override, the model keeps the yaml values

    Returns:
        kinetic_start - kinetic parameter name -> start value, e.g. {"beta": 0.41}
        z0_start      - compartment name -> start value (people), e.g. {"E": 21.3, "R": 0.0};
                        the table's z0.E column becomes "E". {} on the old z0 path

    Args:
        cfg - the run's config (a job's config, with its own ode_init.row)
    """
    method = cfg.ode_init.method
    if method == "fixed_initial_value" or method in SEED_METHODS:
        return {}, {}
    if method not in MULTISTART_METHODS:
        raise ValueError(f"Unknown ode_init.method {method}")

    # the table the callback wrote before the jobs: sweep folder / ode_init_<prior>.csv
    prior_name = HydraConfig.get().runtime.choices.priors

    # table already exists due to Callback, so we're just looking for it
    table_path = Path(HydraConfig.get().sweep.dir) / f"ode_init_{prior_name}.csv"
    table = pd.read_csv(table_path, index_col="row")

    # the names this run's config expects, read from the config (never from the column names):
    # kinetic parameters, then z0 entries (none for the old z0 path), each in yaml order
    kinetic_names = [name for name, _ in _kinetic_blocks(cfg.priors.prior)]
    initial_cond_names = [name for name, _ in _initial_condition_blocks(cfg.priors.get("z0"))]

    # the table must be for this run's prior: its columns are kinetic names, then z0.<name>
    expected_columns = kinetic_names + [f"z0.{name}" for name in initial_cond_names]
    if list(table.columns) != expected_columns:
        raise ValueError(
            f"{table_path} has columns {list(table.columns)}, "
            f"but this run's kinetic parameters and z0 entries are {expected_columns}"
        )

    # this job's row; float() so the values are plain numbers
    row = cfg.ode_init.row
    kinetic_start = {name: float(table.loc[row, name]) for name in kinetic_names}
    z0_start = {name: float(table.loc[row, f"z0.{name}"]) for name in initial_cond_names}
    return kinetic_start, z0_start


def run_key(cfg: DictConfig) -> jax.Array:
    """
    This run's JAX random key, passed to build_model (network weights, z0 entries drawn at
    random rather than read from the table, predictor).

    fixed_initial_value  - PRNGKey(experiments.seed)
    multistart_*         - a different key per row, so each start also gets its own network
                           weights; reproducible from (experiments.seed, ode_init.row).
                           For multistart_seeds that is the only difference between rows

    Returns:
        key - the run's key

    Args:
        cfg - the run's config (a job's config, with its own ode_init.row);
              a saved config without ode_init counts as fixed_initial_value
    """
    key = jax.random.PRNGKey(int(cfg.experiments.seed))
    method = OmegaConf.select(cfg, "ode_init.method", default="fixed_initial_value")
    if method == "fixed_initial_value":
        return key
    if method not in MULTISTART_METHODS + SEED_METHODS:
        raise ValueError(f"Unknown ode_init.method {method}")

    # fold_in(key, n) makes a new key from a key and an integer: same inputs, same key.
    # The salt first moves run keys away from the starts-table keys (both seeds default to 0),
    # then the row gives each start its own key.
    # https://docs.jax.dev/en/latest/_autosummary/jax.random.fold_in.html
    key = jax.random.fold_in(key, RUN_KEY_SALT)
    return jax.random.fold_in(key, int(cfg.ode_init.row))


def model_ode_start(model: eqx.Module) -> dict[str, float]:
    """
    The kinetic parameters & z0 a built model starts from, read off the model itself (before training).
    Recorded in run_info.json, so a run's actual start can be checked against its table row
    (same names as the table's columns).

    Returns:
        model_start - kinetic parameter name or "z0.<name>" -> value, e.g.
                      {"beta": 0.41, "z0.E": 21.3}; no kinetic entries for a model without an
                      ODE prior (MlpNode), no z0 entries on the old z0 path

    Args:
        model - the model from build_model
    """
    # kinetic parameters: only models with an ODE prior (an MlpNode has none)
    prior = getattr(model, "prior", None)
    kinetic_start = {}
    if prior is not None:
        kinetic_start = {name: float(value) for name, value in prior.kinetic_parameters.items()}

    # z0 / initial conditions: initial value for each compartment, new z0 path only
    # (model.z0_params is None on the old path, which the MlpNode always uses);
    # MassConservation (S) has no value of its own and no column
    initial_condition_start = {}
    z0_params = getattr(model, "z0_params", None)     # None for a model without an ODE (baselines)
    if z0_params is not None:
        initial_condition_start = {f"z0.{name}": float(int_cond.value)
                                   for name, int_cond in z0_params.items()
                                   if isinstance(int_cond, IntegrationInitialCondition)}

    model_start = {**kinetic_start, **initial_condition_start}
    return model_start


def ode_init_info(*,
                prior_cfg: Mapping[str, Any],
                prior_name: str,
                method: str,
                ode_init_seed: int,
                n_starts: int,
                sampled_params: Sequence[str],
                u_table: Float[Array, "n_starts n_params"],
                z0_cfg: Mapping[str, Any] | None = None, # None is for the OLD METHOD
                ) -> dict:
    """
    How a table of starts was made: the content of ode_init_<prior>.json.

    Every kinetic parameter & z0 (the csv's columns, yaml order) gets its bounds, value,
    start_dist (None if it has none), trainable, and why it starts where it does:
        method              - has a start_dist: drawn, one of sampled_params; the label is
                              the method, e.g. multistart_latin_hyper_cube
        fixed_initial_value - no start_dist: starts at its value

    Returns:
        info - plain python dict

    Args:
        prior_cfg      - the prior block of the config, cfg.priors.prior
        prior_name     - the prior's config file name, hydra.runtime.choices.priors
        method         - ode_init.method
        ode_init_seed  - ode_init.ode_init_seed
        n_starts       - number of rows of the table
        sampled_params - names of the sampled parameters (z0 ones as z0.<name>), column order
                         of u_table
        u_table        - (n_starts, len(sampled_params)) u of the sampled parameters
        z0_cfg         - the z0 block of the config, cfg.priors.z0; None on the old z0 path
    """
    parameters = {}
    for name, block in _kinetic_blocks(prior_cfg):
        trainable = bool(block.get("trainable", False))
        start_dist = block.get("start_dist")

        # why this parameter starts where it does
        if name in sampled_params:
            # has a start_dist: drawn by the multistart's method
            start = method
        else:
            # no start_dist: starts at its value
            start = "fixed_initial_value"

        parameters[name] = {
            "trainable": trainable,
            "start": start,
            "lower": float(block.lower),
            "upper": float(block.upper),
            "value": None if block.get("value") is None else float(block.value), # none for random init
            # config block -> plain dict
            "start_dist": None if start_dist is None else OmegaConf.to_container(start_dist),
        }

    # z0 entries, after the kinetic ones (none on the old z0 path)
    for name, block in _initial_condition_blocks(z0_cfg):
        column = f"z0.{name}"          # the table's column name, also in sampled_params
        start_dist = block.get("start_dist")
        parameters[column] = {
            "trainable": bool(block.get("trainable", False)),
            "start": method if column in sampled_params else "fixed_initial_value",
            # bounds only exist for trainable entries (R has none)
            "lower": None if block.get("lower") is None else float(block.lower),
            "upper": None if block.get("upper") is None else float(block.upper),
            "value": None if block.get("value") is None else float(block.value),
            "start_dist": None if start_dist is None else OmegaConf.to_container(start_dist),
        }

    return {
        "prior": prior_name,
        "method": method,
        "ode_init_seed": int(ode_init_seed),
        "n_starts": int(n_starts),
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
        csv_path  - save_dir / ode_init_<prior>.csv: row, then one column per kinetic parameter,
                    then one per z0 entry (z0.<name>)
        json_path - save_dir / ode_init_<prior>.json: info

    Args:
        save_dir   - the sweep folder
        prior_name - the prior's config file name, hydra.runtime.choices.priors
        columns    - every kinetic parameter, then every z0 entry (z0.<name>), in yaml order
                     -> its start in every run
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
