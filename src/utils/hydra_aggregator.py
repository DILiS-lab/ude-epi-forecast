"""
We want to aggregate a Hydra multurun


Hydra creates:

multirun/YYYY-MM-DD/HH-MM-SS/
0/
1/
2/
multirun.yaml


Each numbered run directory is expected to contain:
    - Hydra metadata: .hydra/config.yaml or hydra_config/config.yaml
    - Hydra overrides: .hydra/overrides.yaml or hydra_config/overrides.yaml
    - Saved run outputs: *_results.npz

This script collects:
    1. scalar metrics/config metadata into sweep_summary.csv
    2. selected time-series arrays into arrays.npz
    3. plots into aggregate_<name>/plots/
    4. run logs into aggregate_<name>/sweep.log

Use aggregate_multirun(...) for ordinary sweeps.
NOTE : for rolling forecast-origin sweeps,
Use horizon_aggregator(...)
since prediction arrays have different lengths and cannot be stacked directly.


## List of functions (in file order)

Start here:
aggregate_multirun (normal sweeps),
horizon_aggregator (rolling-origin sweeps),


1)  CORE_SCALARS - cols of sweep_summary.csv
2)  aggregate_name_from_config - aggregate folder name from multirun cfg
3)  _select - read a nested config key
4)  _learning_rate - a run's starting learning rate
5)  _run_info - a run's run_info.json;
6)  _construction_columns - constructions
7)  evaluate_success_failed_run - outcome label per run (not written yet!!!)
8)  horizon_aggregator - rolling-origin sweeps: aggregate + train_end column + predictions grid
9)  rolling_origin_summary - mean +/- std over the forecast origins
10) scan_multirun_subdirs -
11) RunRecord - one run: job number, folder, status, error, loaded run
12) read_status - how a run ended (from run_info.json)
13) load_sweep - loads each run once (RunRecord), failed runs too
14) STORE_ONCE_KEYS - arrays the same in every run, stored once in arrays.npz
15) stack_arrays - per-run arrays stacked into arrays.npz
16) _choices - a run's Hydra group choices
17) load_one_run - config, results npz and overrides of one run folder
18) make_aggregate_dir - creates aggregate_<name>_<date>/
19) aggregate_name - folder name from the loaded runs (preset + data)
20) scalar_or_nan - one scalar from a run's npz; NaN if the key is missing
21) _parse_training_time - from run.log
22) extract_scalar_row - one sweep_summary.csv row
23) summary_table - sweep_summary.csv: the completed runs' run_summary.csv stacked
23a) write_run_summary - a run's own run_summary.csv (called by main.py after save_run)
24) _read_overrides - a run's overrides.yaml as a list
24a) _override_values - that list as {key: value}
25) status_table - sweep_status.csv, all runs
26) status_counts - fin/fail
27) copy_plots - per-run plots copied into aggregate/plots/runs/<plot>/ (called by hand, not by the aggregation)
28) _aggregate_logs - every run.log into aggregate/sweep.log
29) AggregateResult - what aggregate_records returns (out_dir, records, summary, status, arrays)
30) DEFAULT_ARRAYS - what aggregate_multirun stacks into arrays.npz by default
31) aggregate_records - writes the aggregate folder (tables, arrays, plots, logs)
32) aggregate_multirun - runner
33) lookup_dir - find old aggregate folders
34) aggregate_from_cli - run from the terminal


"""

from __future__ import annotations
from dataclasses import dataclass, replace
import json
from datetime import date
from pathlib import Path
from typing import Any
from shutil import copy2
import re
import numpy as np
import pandas as pd
from omegaconf import OmegaConf, DictConfig

# local import
from src.utils.load_run import _read_yaml, LoadedRun, load_hydra_run
from src.utils.printing_reporting import print_multirun_end, sweep_values   # aggregate_from_cli
from src.models.model_utils.ude_consistency import CONSTRUCTIONS


# All scalar keys saved by save_run.py: the scalar columns of every run_summary.csv
# (write_run_summary); scalar_or_nan returns NaN for any key absent in a run.
CORE_SCALARS: list[str] = [
    # forecast-window error
    "forecast/mse",
    "forecast/mae",
    "forecast/rel_rmse",

    # train-window error
    "train/mse",
    "train/mae",
    "train/rel_rmse",

    # generalisation gap
    "generalisation/rmse",
    "generalisation/mse",
    "generalisation/mae",
    "generalisation/rel_rmse",

    # peak timing/magnitude
    "train_peak/obs_idx",
    "train_peak/pred_idx",
    "train_peak/diff_idx",
    "train_peak/obs_mag",
    "train_peak/pred_mag",
    "train_peak/diff_mag",
    "train_peak/rel_diff",
    "forecast_peak/obs_idx",
    "forecast_peak/pred_idx",
    "forecast_peak/diff_idx",
    "forecast_peak/obs_mag",
    "forecast_peak/pred_mag",
    "forecast_peak/diff_mag",
    "forecast_peak/rel_diff",

    # window/data sizing
    "window/training_length",
    "window/forecast_length",
    "window/n_train",
    "window/n_forecast",
    "num_train",
    "num_forecast",

    # timing
    "time/split_time",
    "time/forecast_end",

    # training history
    "train/final_epoch",
]



def aggregate_name_from_config(config: DictConfig) -> str:
    """
    Returns:
        name - "<preset>_<data>" for the aggregate folder, from the multirun's own config
    Args:
        config - the config Hydra passes to on_multirun_start / on_multirun_end
    """
    preset = str(_select(config, "preset_name", default="") or "multirun_results")
    data = _select(config, "data.name")
    return preset if data == "none" else f"{preset}_{data}"



def _select(cfg, key: str, default="none"):
    """
    helper for reading nested names e.g. interaction level and type
    normal pull fails for models that do not have that config field
    (e.g. pure MLPs or pure priors).

    Example:
        _select(cfg, "architecture.model.interaction_type")
    returns "none" if the path is missing or explicitly None.
    """
    value = OmegaConf.select(cfg, key, default=default)
    return default if value is None else value


def _learning_rate(cfg) -> float:
    """
    The run's starting learning rate. The training configs give optax a schedule
    (learning_rate: {init_value: ...}); a plain number is taken as it is.

    Returns:
        lr - the initial learning rate; nan if the config has none
    """
    lr = _select(cfg, "training.optimizer.learning_rate", default=None)
    if lr is None:
        return float("nan")
    if isinstance(lr, (int, float)):
        return float(lr)
    return float(_select(lr, "init_value", default=float("nan")))


def _run_info(run_dir: Path) -> dict:
    """
    The run's run_info.json (what produced the run, the link it used); {} for runs saved
    before it existed.
    """
    path = run_dir / "run_info.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _construction_columns(cfg) -> dict[str, str]:
    """
    construction, interaction_level and interaction_type for a run's summary row.

    A run that names a construction gets its level and type from CONSTRUCTIONS.
    Pure priors (construction "none"), MLP NODEs, and runs saved before
    constructions were named have their level and type read from the config
    fields directly, so old and new sweeps aggregate into the same columns.
    """
    name = str(_select(cfg, "architecture.model.construction")).lower()
    if name in CONSTRUCTIONS and name != "none":
        level, itype = CONSTRUCTIONS[name]
    else:
        level = _select(cfg, "architecture.model.interaction_level")
        itype = _select(cfg, "architecture.model.interaction_type")
    return {
        "construction": name,
        "interaction_level": str(level),
        "interaction_type": str(itype),
    }


def evaluate_success_failed_run(row: pd.Series, y_peak: float) -> str:
    """
    Returns:
        outcome - "ok" | "nonfinite" | "predicts_zero" | "worse_than_baseline"
    """




def horizon_aggregator(multirun_dir: str | Path,
                       *,
                       out_dir: Path | None = None) -> AggregateResult:
    """
    This function is designed for the task of rolling horizon evaluation
    of forecasting
    already have aggregate_multirun function so really this is just
    a wrapper for a specific task


    A typical sweep loops over [seeds] x [train_ends] x [priors].
    train_start is fixed; only train_end changes.

    Adds rolling-origin-specific columns on top of the base aggregation:
      - train_end:        forecast origin (read from each run's config)
      - train_loss_final: last value of the training loss curve
    (prior is already a column of the base aggregation)


    the problem is the preds array will be different lengths

    Returns:
        result - AggregateResult; result.summary has the extra columns,
            result.out_dir is the aggregate folder (also holds rolling_origin_summary.csv
            and predictions_grid.csv)

    Args:
        multirun_dir - the sweep folder, e.g. multirun/2026-06-11/12-30-00
        out_dir - the aggregate folder to write into (the callback passes the one it made in
            on_multirun_start); None = make one, see aggregate_records
    """
    # normalise the path: expand ~ and make absolute
    multirun_dir = Path(multirun_dir).expanduser().resolve()

    # load every run once (failed runs are kept, see sweep_status.csv)
    records = load_sweep(multirun_dir)
    completed = [rec for rec in records if rec.status == "completed"]
    if not completed:
        raise RuntimeError(f"No successful runs found in multirun directory {multirun_dir}")

    # run the base aggregator
    # chosen_arrays:  one array per run -> stacked into arrays.npz
    # (the scalar columns are each run's run_summary.csv)

    #  ts_forecast_raw is fixed shape (horizon,) for every run so it stacks cleanly
    #  preds_raw is NOT here because it's variable length (train_end slides)
    result = aggregate_records(
        multirun_dir,
        records,
        chosen_arrays=["ts_forecast_raw", "train/loss"],
        out_dir=out_dir,   # passed through; None = aggregate_records makes the folder
    )
    horizon_df = result.summary.copy()
    agg_dir = result.out_dir

    # the rolling-origin sweep variable, read from each run's own config
    # (used to be parsed from the overrides string, e.g. "experiments.train_end=25")
    train_end_by_run = {
        rec.run_num: _select(rec.run.cfg, "experiments.train_end", default=np.nan)
        for rec in records if rec.status == "completed"
    }
    horizon_df["train_end"] = horizon_df["run_num"].map(train_end_by_run)

    # (train_loss_final is already a column: extract_scalar_row adds it for every run)

    # overwrite sweep_summary.csv now that we have the extra columns
    horizon_df.to_csv(agg_dir / "sweep_summary.csv", index=False)

    # mean +/- std of the forecast metrics across the forecast origins (train_end values)
    group_cols = ["prior"] if horizon_df["prior"].nunique() > 1 else None
    rolling_origin_summary(horizon_df, agg_dir, group_cols=group_cols)

    # -----------------------------------------------------------------
    # Build a predictions DataFrame on a common integer time grid.
    #
    # preds_raw is variable length (train_end slides)
    # Instead: place each run's predictions at the correct day indices,
    # NaN everywhere else.
    #
    # Result shape: (n_runs, max_t+1)
    #   rows  = run_num (0, 1, 2, ...), every launched run (failed runs stay NaN)
    #   cols  = day index (0, 1, ..., max_t)
    #   value = model prediction at that day, NaN if outside run window
    #
    # max_t is the largest last time point over the completed runs
    # (the run with the largest train_end that didn't fail).
    # -----------------------------------------------------------------
    max_t = max(int(rec.run.results["ts_raw"].astype(int)[-1]) for rec in completed)

    full_grid = list(range(max_t + 1))
    pred_df = pd.DataFrame(np.nan, index=[rec.run_num for rec in records], columns=full_grid)

    for rec in completed:
        ts    = rec.run.results["ts_raw"].astype(int) # index
        preds = rec.run.results["preds_raw"]
        for t, p in zip(ts.tolist(), preds.tolist()):
            pred_df.loc[rec.run_num, t] = float(p)

    pred_df.to_csv(agg_dir / "predictions_grid.csv")

    return replace(result, summary=horizon_df)


def rolling_origin_summary(
    horizon_df: pd.DataFrame,
    agg_dir: Path,
    group_cols: list[str] | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """
    Collapse the rows of horizon_df (one row per forecast origin, i.e. per train_end)
    into mean +/- std across the origins, optionally grouped by group_cols (e.g.
    ["prior"] if more than one prior was swept alongside train_end).

    Writes rolling_origin_summary.csv to agg_dir and returns it.

    Returns:
        origin_df - one row per group (or one row): <metric>_mean, <metric>_std, n_origins

    Args:
        horizon_df - summary table of a rolling-origin sweep (horizon_aggregator)
        agg_dir - the aggregate folder to write into
        group_cols - sweep_summary.csv columns to group by; None = all runs together
        metrics - sweep_summary.csv columns to summarise; default forecast rmse, rel_rmse, mae

    Important:
        metrics must refer to columns in sweep_summary.csv, not raw .npz keys.
        All metric names use underscores (e.g. "forecast_rel_rmse"), not slashes.
    """
    if metrics is None:
        metrics = ["forecast_mse", "forecast_rel_rmse", "forecast_mae"]

    if group_cols:
        origin_df = horizon_df.groupby(group_cols)[metrics].agg(["mean", "std"])
        origin_df.columns = [f"{metric}_{stat}" for metric, stat in origin_df.columns]
        origin_df["n_origins"] = horizon_df.groupby(group_cols).size()
        origin_df = origin_df.reset_index()
    else:
        stats = horizon_df[metrics].agg(["mean", "std"])
        origin_df = pd.DataFrame({
            f"{metric}_{stat}": [stats.loc[stat, metric]]
            for metric in metrics for stat in ["mean", "std"]
        })
        origin_df.insert(0, "n_origins", len(horizon_df))

    origin_df.to_csv(agg_dir / "rolling_origin_summary.csv", index=False)
    return origin_df


def scan_multirun_subdirs(multirun_dir: str |  Path) -> list[Path]:
    """
    We want to find all of the numbered sub dirs

    multirun/YYYY-MM-DD/HH-MM-SS/
    0/
    1/
    2/

    Returns:
        [Path(".../0"),  Path(".../1"),  Path(".../2"),   ]
    """
    # convert to path
    multirun_dir = Path(multirun_dir)

    # expand ~
    multirun_dir = multirun_dir.expanduser()

    # convert relative path to absolute path
    multirun_dir = multirun_dir.resolve()


    run_dirs: list[Path] = []

    for sub_path in multirun_dir.iterdir():
        is_directory = sub_path.is_dir()
        is_numbered_run = sub_path.name.isdigit()  # hydra multirun sub dir labelled by int

        if is_directory and is_numbered_run:
            run_dirs.append(sub_path)

    run_dirs = sorted(run_dirs, key=lambda paths: int(paths.name))
    return run_dirs



#-----------------------------------------------------#
# One record per run folder, loaded once
#-----------------------------------------------------#

@dataclass(frozen=True)
class RunRecord:
    """
    One numbered run folder of a sweep, loaded once (see load_sweep).

    Attributes:
        run_num - Hydra job number (the folder name, e.g. 3 for .../3/)
        run_dir - absolute path of the run folder
        status - "completed" | "failed" | "killed" | "missing" | "no_results" (see read_status)
        error - "ExceptionType: message" saved by a failed run, else ""
        run - the loaded run (cfg, results, hydra_cfg, overrides); None unless completed
    """
    run_num: int
    run_dir: Path
    status: str
    error: str
    run: LoadedRun | None


def read_status(run_dir: Path) -> tuple[str, str]:
    """
    How a run ended, read from its run_info.json.

    Returns:
        status - one of
            "completed"  - run_info.json says completed
            "failed"     - run_info.json says failed (main caught an exception)
            "killed"     - still "running": the process was stopped from outside
                           (Slurm timeout, out of memory, ctrl-C)
            "missing"    - no run_info.json and no *_results.npz: nothing was saved
            "no_results" - a run from before run_info.json had a status field,
                           with no *_results.npz (failed or killed; can't tell which)
        error - the error message saved by a failed run, else ""
        Runs from before run_info.json existed (or before it had a status field)
        are "completed" if they have a *_results.npz.

    Args:
        run_dir - one numbered run folder, e.g. multirun/<date>/<time>/3
    """
    has_results = any(Path(run_dir).glob("*_results.npz"))

    info_path = Path(run_dir) / "run_info.json"
    if not info_path.exists():
        # older runs have no run_info.json at all: judge by the results file
        return ("completed" if has_results else "missing"), ""

    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)

    status = info.get("status")
    if status is None:
        # run saved before run_info.json had a status field: judge by the results file
        return ("completed" if has_results else "no_results"), ""

    if status == "running":
        # main never got to write completed / failed
        return "killed", ""

    return str(status), str(info.get("error", ""))


def load_sweep(sweep_dir: str | Path) -> list[RunRecord]:
    """
    Load every numbered run folder of a sweep once, failed ones included.

    Returns:
        records - one RunRecord per run folder, in run_num order. Only completed runs
            carry the loaded run (rec.run); the others keep their status and error, so
            every launched run is counted.

    Args:
        sweep_dir - the multirun folder, e.g. multirun/2026-10-29/19-25-15
            (any folder with numbered run sub-folders works)

    Example:
        records = load_sweep("multirun/2026-10-29/19-25-15")
        completed = [r for r in records if r.status == "completed"]
    """
    sweep_dir = Path(sweep_dir).expanduser().resolve()

    records: list[RunRecord] = []
    for run_dir in scan_multirun_subdirs(sweep_dir):
        status, error = read_status(run_dir)

        run = None
        if status == "completed":
            try:
                run = load_hydra_run(run_dir)
                # no run_summary.csv check here: runs from before it existed are still
                # completed, summary_table builds their row
            except FileNotFoundError:
                # run_info.json says completed, but the results npz or config is gone
                run = None
                status = "no_results"

        records.append(RunRecord(
            run_num=int(run_dir.name),
            run_dir=run_dir,
            status=status,
            error=error,
            run=run,
        ))

    return records


# only want to store the chosen time series of the dataset once
# for horizon scans we probably just want to store the boundary point/index
STORE_ONCE_KEYS = {"ts_raw", "grid_ts_raw", "y_raw", "correction_active_idx"}
# per-epoch arrays: runs that stopped early are shorter; padded with NaN at the end so they
# stack (epoch 1 is column 0 for every run, matplotlib skips the NaN)
NAN_PAD_KEYS = {"train/loss"}


def stack_arrays(records: list[RunRecord],
                 chosen_arrays: list[str],
                 store_once: set[str] = STORE_ONCE_KEYS,
                 nan_pad: set[str] = NAN_PAD_KEYS,
                 ) -> dict[str, np.ndarray]:
    """
    Stack the chosen arrays of the completed runs, one row per run, for arrays.npz.
    No files are written.

    Returns:
        arrays_to_save - {"run_num": run numbers of the completed runs,
                          <key>: array of shape (n_runs, ...) for each stackable key,
                          <store-once key>: the first run's copy, e.g. ts_raw}
            keys have "/" replaced by "_" (e.g. "train/loss" -> "train_loss").
            Keys whose shapes differ between runs are skipped (printed).

    Args:
        records - from load_sweep; runs that are not completed are ignored
        chosen_arrays - keys of the results npz to collect, e.g. ["preds_raw", "train/loss"]
        store_once - keys that are the same for every run (time axis, data), stored once
        nan_pad - 1-D keys padded with NaN at the end to the longest run when lengths differ,
            e.g. train/loss of runs that stopped early: (1191,) and (3000,) -> (2, 3000)
    """
    completed = [rec for rec in records if rec.status == "completed"]

    # Shape (n_runs, T) if each run has same T.
    arrays_to_save: dict[str, np.ndarray] = {
        "run_num": np.asarray([rec.run_num for rec in completed], dtype=int)
    }

    stacked_arrays: dict[str, list[np.ndarray]] = {
        key: [] for key in chosen_arrays
    }

    # collect chosen arrays
    for rec in completed:
        arrays = rec.run.results
        for key in chosen_arrays:
            if key in arrays:
                stacked_arrays[key].append(np.asarray(arrays[key]))

    stacked_array_count = 0
    for key, values in stacked_arrays.items():
        # values is a list of arrays
        # e.g.
        # ts_raw (from run 0 )
        # ts_raw (from run 1 )
        # etc

        if len(values) == 0:
            continue

        clean_key = key.replace("/", "_")

        #-----------------------------------------------------#
        # Store time once
        #-----------------------------------------------------#
        if key in store_once:
            # time
            arrays_to_save[clean_key] = np.asarray(values[0])
            # values = list of arrays
            # values[0] is the time series from the first run
            continue # stick stacking step for ts_raw

        stacked_array_count +=1
        try:
            # stack requires same length, not sure how to generalise this or
            # if we would need to
            # for NCDE we must concat preds(traain) * preds(forecast)
            arrays_to_save[clean_key] = np.stack(values, axis=0)

            # Variable-length arrays are skipped; rolling-origin forecasts are handled
            # separately by horizon_aggregator(...).
        except ValueError:
            if key in nan_pad and all(v.ndim == 1 for v in values):
                longest = max(len(v) for v in values)
                arrays_to_save[clean_key] = np.stack(
                    [np.pad(v.astype(float), (0, longest - len(v)), constant_values=np.nan)
                     for v in values], axis=0)
                continue
            # If shapes differ, skip for now
            print(f"On {stacked_array_count} Skipping array {key!r}: shapes do not match")

    return arrays_to_save


def _choices(run: LoadedRun) -> dict:
    """
    Returns:
        choices - Hydra's config-group choices for this run, e.g. {"priors": "seir"},
            read from hydra_config/hydra.yaml; {} if it isn't there

    Args:
        run - one loaded run (load_run.load_hydra_run)
    """
    hydra_meta = run.hydra_cfg or {}
    return ((hydra_meta.get("hydra") or {}).get("runtime") or {}).get("choices") or {}


def load_one_run(run_dir: Path,
                 )-> tuple[DictConfig, dict[str, np.ndarray], list[str], dict]:
    """
    We load one run, this can be looped over .

    loads:  1) .hydra/config.yaml
            2) .hydra/overrides.yaml   [ command line overrides]
            3) *_results.npz

    Now a thin wrapper around load_run.load_hydra_run (one loader for the whole
    repo); kept because plotting_aggregate.py calls it. Inside this file use
    load_sweep, which loads every run once.

    Returns

    cfg : OmegaConf DictConfig - full cfg for this run
    arrays: Dict of what is saved
    overrides : list of command line overrides used in this run
    choices : Hydra's config-group choices, e.g. {"priors": "seir"}


    must have config.yaml for hyperpara / run
    must have results.npz
    """
    run = load_hydra_run(run_dir)
    return run.cfg, run.results, run.overrides, _choices(run)



def make_aggregate_dir(multirun_dir: Path, new_dir_name: str = "multirun") -> Path:
    """
    Create aggregate_<new_dir_name>_DD_MM_YYYY inside multirun_dir.

    If it already exists it is reused: the files written into it are overwritten,
    nothing is deleted, so aggregating the same sweep twice gives the same result.

    Returns:
        out_dir - the aggregate folder
    """
    date_str = date.today().strftime("%d_%m_%Y")
    out_dir = multirun_dir / f"aggregate_{new_dir_name}_{date_str}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def aggregate_name(records: list[RunRecord]) -> str:
    """
    Returns:
        name - "<preset>_<data>" for the aggregate folder, from the first completed run;
            "multirun_results" if no run completed

    Args:
        records - from load_sweep
    """
    # derive directory name from preset_name — try config first, fall back to overrides
    for rec in records:
        if rec.status != "completed":
            continue
        cfg, overrides = rec.run.cfg, rec.run.overrides
        preset = str(getattr(cfg, "preset_name", None) or "")
        if not preset:
            # fallback: parse "presets=xxx" from the Hydra overrides list
            preset = next(
                (o.split("=", 1)[1] for o in overrides if o.startswith("presets=")),
                "multirun_results",
            )
        data_name = _select(cfg, "data.name")
        if data_name and data_name != "none":
            return f"{preset}_{data_name}"
        return preset
    return "multirun_results"


def scalar_or_nan(arrays: dict[str, np.ndarray], key: str) -> float:
    """
    Extract one scalar from the saved result dictionary.

    Returns NaN if the key is absent or if the value is not scalar.
    """
    if key not in arrays:
        return float("nan")

    value = np.asarray(arrays[key])

    if value.size != 1:
        return float("nan")

    return float(value.reshape(-1)[0])



def _parse_training_time(run_dir: Path, log_filename: str = "run.log") -> float:
    """
    Parse 'Training finished in X.XXs' from run.log.
    Returns NaN if the log is missing or the line is not found.
    """
    log_path = run_dir / log_filename
    if not log_path.exists():
        return float("nan")
    match = re.search(r"Training finished in ([\d.]+)s", log_path.read_text(encoding="utf-8"))
    return float(match.group(1)) if match else float("nan")



### NOTE:
# one hydra run becomes one row in the aggregated dataframe
# # The row contains two types of information:
#   1. config metadata: model, prior, seed, loss, interaction type, etc.
#   2. scalar outputs: forecast_mse, forecast_rel_rmse, final epoch, etc.


def extract_scalar_row(
    rec: RunRecord,
    chosen_scalars: list[str],
    sweep_dir: Path,
) -> dict[str, Any]:
    """
    Want a summary of multirun object
    just scalers.
    Each run will add one row

    NOTE: takes in a list of chosen scalers to store

    Non-scalar arrays are not stored here. They are handled separately in
        arrays.npz by stack_arrays(...).

    Returns:
        row - one sweep_summary.csv row (config metadata + chosen scalars) for this run

    Args:
        rec - one completed run from load_sweep
        chosen_scalars - keys of the results npz to store, e.g. "forecast/rmse"
        sweep_dir - the sweep folder; run_dir is written relative to it (e.g. "3")
    """
    cfg = rec.run.cfg
    arrays = rec.run.results
    overrides = rec.run.overrides
    choices = _choices(rec.run)

    # relative to the sweep folder, so it doesn't depend on where the sweep lives
    # (used to be relative to multirun_dir.parents[2], which assumed multirun/<date>/<time>)
    relative_run_dir = rec.run_dir.relative_to(sweep_dir)


    # Non-scalar arrays are not stored here. They are handled separately in
    # arrays.npz by stack_arrays(...).
    row: dict[str, Any] = {
        "run_num": rec.run_num,
        "run_dir": str(relative_run_dir),

        "preset_name": str(_select(cfg, "preset_name")),
        "model": str(_select(cfg, "architecture.name", default=(choices or {}).get("architecture", "none"))),
        "model_family": str(_select(cfg, "architecture.family")),
        "prior": str(_select(cfg, "priors.name", default=(choices or {}).get("priors", "none"))),
        "data": str(_select(cfg, "data.name")),
        "y_scaler": str(_select(cfg, "data.modelling_space.y_scaler")),
        "training": str(_select(cfg, "training.name")),
        "num_epochs": int(cfg.training.num_epochs),
        "lr": _learning_rate(cfg),
        "seed": int(cfg.experiments.seed),

        # ODE initialisation (configs/ode_init/): the method, which table (ode_init_seed) and
        # which row of it this run started from (multistarts; table in the sweep folder,
        # ode_init_<prior>.csv). -1 where the method has none, "none" for runs from before ode_init.
        "ode_init_method": str(_select(cfg, "ode_init.method")),
        "ode_init_seed": int(_select(cfg, "ode_init.ode_init_seed", default=-1)),
        "ode_init_row": int(_select(cfg, "ode_init.row", default=-1)),

        **_construction_columns(cfg),
        "link": _run_info(rec.run_dir).get("link", "unknown"),
        "loss": str(_select(cfg, "training.loss")),

        "overrides": " ".join(overrides),
    }

    # Network size. "nn" is the capacity group chosen (small / standard / large, configs/nn/);
    # width_size and depth are what the network actually got, read from architecture.mlp
    # (every architecture with a network keeps it there; mlp.yaml sets its own size inline,
    # so for pure MLP-NODE runs these can differ from the nn group). pure_prior has no network.
    row["nn"] = str((choices or {}).get("nn", "none"))
    if _select(cfg, "architecture.mlp") not in (None, "none"):
        row["width_size"] = int(cfg.architecture.mlp.width_size)
        row["depth"] = int(cfg.architecture.mlp.depth)

    # Scalar result metrics from the .npz file.
    for key in chosen_scalars:
        clean = key.replace("/", "_")
        row[clean] = scalar_or_nan(arrays, key)

    # final value of the training loss curve (train/loss is saved per epoch)
    row["train_loss_final"] = float(arrays["train/loss"][-1])

    # kinetic parameters the model started from (run_info["start"], written by main.py):
    # one start_<name> column each, e.g. start_beta. None for an MLP-NODE (no prior) and for
    # runs saved before run_info had "start".
    for name, value in _run_info(rec.run_dir).get("start", {}).items():
        row[f"start_{name}"] = float(value)

    row["train_time_s"] = _parse_training_time(rec.run_dir)

    # every override this run was started with gets its own column, named by its key
    # (e.g. training.optimizer.learning_rate.init_value), so any swept setting is a column,
    # not only the ones named above. Existing columns keep their names; Hydra's own settings
    # (hydra.*) are left out.
    for key, value in _override_values(overrides).items():
        row.setdefault(key, value)

    return row


def _number_or_text(value: str) -> Any:
    """
    Returns:
        value - as a float if it is a number (e.g. "0.01"), otherwise the text unchanged

    Args:
        value - one override's value, as written on the command line
    """
    try:
        return float(value)
    except ValueError:
        return value


def summary_table(records: list[RunRecord],
                  sweep_dir: Path,
                  ) -> pd.DataFrame:
    """
    sweep_summary.csv: one row per **completed** run, in run_num order. No files are written.
    Each row is the run's own run_summary.csv (written by main.py when the run finished),
    with run_num and run_dir set for this sweep. Runs from before run_summary.csv existed
    get the same row built now (extract_scalar_row), so old sweeps can still be aggregated.

    Rows line up with the rows of the stacked arrays (stack_arrays), which the
    plots in plotting_aggregate.py rely on. Runs that did not complete are not
    rows here; they are in status_table / sweep_status.csv.

    Returns:
        summary_df - one row per completed run

    Args:
        records - from load_sweep
        sweep_dir - the sweep folder (for the run_dir column)
    """
    rows: list[dict[str, Any]] = []
    for rec in records:
        if rec.status != "completed":
            continue
        summary_path = rec.run_dir / "run_summary.csv"
        if summary_path.exists():
            row = pd.read_csv(summary_path).iloc[0].to_dict()
        else:
            # a run from before run_summary.csv existed: build its row now
            row = extract_scalar_row(rec, CORE_SCALARS, sweep_dir)
        # these depend on where the run sits in this sweep, not on the run itself
        row["run_num"] = rec.run_num
        row["run_dir"] = str(rec.run_dir.relative_to(sweep_dir))
        rows.append(row)
    ## Convert the list of row dictionaries into a pandas table
    return pd.DataFrame(rows)


def write_run_summary(run_dir: Path) -> dict[str, Any]:
    """
    One run's run_summary.csv: the same row the run gets in sweep_summary.csv (extract_scalar_row),
    written into its own folder as soon as it finishes. Called by main.py after save_run, so
    single runs have one too, and a sweep stopped part way keeps the rows of its finished runs.

    Returns:
        row - the row that was written

    Args:
        run_dir - the finished run's folder (results npz and hydra_config already saved)
    """
    run_dir = Path(run_dir)
    rec = RunRecord(
        # a job's folder is its number in a multirun; a single run's folder has a name.
        # Both run_num and run_dir are set again when a sweep is aggregated.
        run_num=int(run_dir.name) if run_dir.name.isdigit() else 0,
        run_dir=run_dir,
        status="completed",
        error="",
        run=load_hydra_run(run_dir),
    )
    row = extract_scalar_row(rec, CORE_SCALARS, sweep_dir=run_dir.parent)
    pd.DataFrame([row]).to_csv(run_dir / "run_summary.csv", index=False)
    return row


def _read_overrides(run_dir: Path) -> list[str]:
    """
    Returns:
        overrides - the run's command-line overrides from hydra_config/overrides.yaml
            (or .hydra/overrides.yaml); [] if neither exists. Works for failed runs too.

    Args:
        run_dir - one numbered run folder
    """
    for hydra_dir in (run_dir / "hydra_config", run_dir / ".hydra"):
        overrides_path = hydra_dir / "overrides.yaml"
        if overrides_path.exists():
            overrides_raw = _read_yaml(overrides_path)
            return overrides_raw if isinstance(overrides_raw, list) else [str(overrides_raw)]
    return []


def _override_values(overrides: list[str]) -> dict[str, Any]:
    """
    Returns:
        values - {key: value} of a run's overrides, numbers as floats; Hydra's own settings
            (hydra.*) are left out. A key given twice keeps its last value, as in Hydra.

    Args:
        overrides - from _read_overrides

    Example:
        ["data=covid", "+ode_init.row=1"] -> {"data": "covid", "ode_init.row": 1.0}
    """
    values = {}
    for override in overrides:
        key, _, value = override.lstrip("+~").partition("=")
        if key and not key.startswith("hydra."):
            values[key] = _number_or_text(value)
    return values


def status_table(records: list[RunRecord]) -> pd.DataFrame:
    """
    sweep_status.csv: one row per **launched** run, failed ones included. No files are written.
    This is the denominator for any success rate ("fits in k of K").

    Returns:
        status_df - columns run_num, status, error, one per swept setting (an override whose
            value differs between runs, e.g. experiments.train_end; empty for a run without
            it), overrides; in run_num order

    Args:
        records - from load_sweep
    """
    overrides = [_read_overrides(rec.run_dir) for rec in records]
    settings = [_override_values(run_overrides) for run_overrides in overrides]
    keys = list(dict.fromkeys(key for values in settings for key in values))
    # "if values": a run without an overrides file says nothing about what was swept
    swept = [key for key in keys
             if len({values.get(key) for values in settings if values}) > 1]

    rows = [
        {
            "run_num": rec.run_num,
            "status": rec.status,
            "error": rec.error,
            **{key: values.get(key) for key in swept},
            "overrides": " ".join(run_overrides),
        }
        for rec, run_overrides, values in zip(records, overrides, settings)
    ]
    return pd.DataFrame(rows, columns=["run_num", "status", "error", *swept, "overrides"])


def status_counts(status_df: pd.DataFrame) -> str:
    """
    Returns:
        text - e.g. "8 completed, 1 failed, 1 killed"

    Args:
        status_df - from status_table
    """
    counts = status_df["status"].value_counts()
    return ", ".join(f"{n} {status}" for status, n in counts.items())



def copy_plots(
        sweep_dir: str | Path,
        out_dir: str | Path | None = None,
        *,
        plot_pattern: str = "*.png",)-> Path:
    """
    want a function to COPY all the plots from the sub dirs into the
    aggregated folder (was move_plots: moving meant a second aggregation found
    no plots, so now the run folders keep theirs)

    Not called by the aggregation: the copies doubled the size of a sweep to
    download. Call it by hand when you want every run's plots in one folder.

    # directory structure:
    multirun/YYYY-MM-DD/HH-MM-SS/
        0/
            plots/
                master_panel_<model>.png
                loss.png

        etc

    want to have, one folder per plot file name (so a new kind of plot gets its own
    folder without being listed anywhere)
     multirun/YYYY-MM-DD/HH-MM-SS/aggregate_<new_dir_name>/
        sweep_summary.csv
        arrays.npz
        plots/
            runs/
                master_panel_<model>/
                    run_0.png
                    run_1.png
                loss/
                    run_0.png

    want only successful runs

    Returns:
        runs_plots_dir - the folder the copies went into, out_dir/plots/runs

    Args:
        sweep_dir    - the multirun folder with the numbered run folders
        out_dir      - the aggregate folder; None = the sweep's only aggregate_* folder
                       (an error if it has none or several, listing them)
        plot_pattern - glob for the plot files in each run's plots/ folder

    Example:
        copy_plots("multirun/2026-11-28/<sweep>")
            -> multirun/2026-11-28/<sweep>/aggregate_<...>/plots/runs/
    """
    sweep_dir = Path(sweep_dir).expanduser()

    if out_dir is None:
        # never guess between several aggregations of the same sweep
        found = sorted(p for p in sweep_dir.glob("aggregate_*") if p.is_dir())
        if len(found) != 1:
            names = ", ".join(p.name for p in found) or "none"
            raise ValueError(f"copy_plots needs out_dir: {sweep_dir} has {len(found)} "
                             f"aggregate_* folders ({names})")
        out_dir = found[0]

    runs_plots_dir = Path(out_dir) / "plots" / "runs"

    # loop over the completed runs (status from run_info.json only, no run is loaded)
    for run_dir in scan_multirun_subdirs(sweep_dir):
        status, _ = read_status(run_dir)
        if status != "completed":
            continue

        # plots dir within sub dir
        source_plots_dir = run_dir / "plots"

        if not source_plots_dir.exists():
            # if there are no plot dir in the subdirs pass
            # eventually may want to replace with a config
            continue

        # find all the plots ( glob searches for filenames matching plot_pattern)
        plot_paths :list[Path] = sorted(source_plots_dir.glob(plot_pattern))

        # now we do the copy

        for plot_path in plot_paths:

            # one folder per kind of plot, named after the file (master_panel_mlp.png
            # -> master_panel_mlp/), the copy named after its run (run_0.png)
            target_dir = runs_plots_dir / plot_path.stem
            target_dir.mkdir(parents=True, exist_ok=True)
            target_destination = target_dir / f"run_{run_dir.name}{plot_path.suffix}"

            # finally copy the file from old path to new path (the run keeps its own)
            copy2(plot_path, target_destination)

    return runs_plots_dir



def _aggregate_logs(
        *,
        records: list[RunRecord],
        out_dir: Path,
        log_filename: str = "run.log",
) -> None:
    """
    Concatenates run.log from each numbered subdir into
    aggregate_<name>/sweep.log, separated by a header per run. Copies, not
    moves -- aggregate_multirun() routinely gets called more than once over
    the same sweep dir (re-running a notebook cell, re-aggregating for
    diagnostics), and a prior move-not-copy behaviour here meant the second
    pass found run.log already gone, silently NaN-ing out train_time_s.

    Every launched run gets a section, failed ones included (their log says why).
    """
    out_log = out_dir / "sweep.log"
    with open(out_log, "w", encoding="utf-8") as combined:
        for rec in records:
            log_path = rec.run_dir / log_filename
            if rec.status == "completed":
                cfg = rec.run.cfg
                header = (f"  Run {rec.run_num} | model={_select(cfg, 'architecture.name')} "
                          f"| data={_select(cfg, 'data.name')}")
            else:
                header = f"  Run {rec.run_num} | status={rec.status} {rec.error}".rstrip()
            combined.write(f"\n{'='*60}\n")
            combined.write(f"{header}\n")
            combined.write(f"{'='*60}\n\n")
            if log_path.exists():
                combined.write(log_path.read_text(encoding="utf-8"))
            else:
                combined.write(f"[no {log_filename} found]\n")



@dataclass(frozen=True)
class AggregateResult:
    """
    What one aggregation produced, so callers don't have to find the folder again.

    Attributes:
        out_dir - the aggregate folder that was written
        records - every run of the sweep (load_sweep)
        summary - sweep_summary.csv, one row per completed run
        status - sweep_status.csv, one row per launched run
        arrays - arrays.npz contents (stack_arrays)
    """
    out_dir: Path
    records: list[RunRecord]
    summary: pd.DataFrame
    status: pd.DataFrame
    arrays: dict[str, np.ndarray]


# what aggregate_multirun keeps by default
DEFAULT_ARRAYS: list[str] = [
    "ts_raw",
    "y_raw",
    "preds_raw",
    "train/loss",
    "compartments_raw",
    "correction_traj",
    "base_values_traj",
    "correction_labels",
    "correction_active_idx",
]


def aggregate_records(
    multirun_dir: Path,
    records: list[RunRecord],
    *,
    chosen_arrays: list[str] | None = None,
    out_dir: Path | None = None,) -> AggregateResult:
    """
    Aggregate a sweep whose runs are already loaded (load_sweep). aggregate_multirun
    and horizon_aggregator both call this, so each run is loaded once.

    Saves into out_dir, by default <multirun_dir>/aggregate_<preset>_<data>_DD_MM_YYYY/:
        sweep_summary.csv       one row per completed run
        sweep_status.csv    one row per launched run (completed / failed / killed / ...)
        arrays.npz        if chosen_arrays is non-empty
        plots/            per-run plots (copied) and ensemble plots
        sweep.log          every run's run.log

    Returns:
        result - AggregateResult (out_dir, records, summary, status, arrays)

    Args:
        multirun_dir - the sweep folder (absolute)
        records - from load_sweep(multirun_dir)
        chosen_arrays - npz keys to stack into arrays.npz; default DEFAULT_ARRAYS
        out_dir - the aggregate folder to write into. The callback passes the folder it
            made in on_multirun_start, so a multirun that runs past midnight still writes
            into one folder. None (CLI, notebook) = make one here from the first
            completed run (aggregate_<preset>_<data>_<date>).
    """
    from src.utils.plotting_aggregate import plot_latent_states_ensemble, plot_correction_ensemble  # lazy: matplotlib
    #-----------------------------------------------#
    # Decide what we want to store
    #-----------------------------------------------#
    if chosen_arrays is None:
        chosen_arrays = DEFAULT_ARRAYS

    #-----------------------------------------------#
    # Where to write
    #-----------------------------------------------#
    # the callback already made the folder at the start of the multirun and passes it in;
    # called by hand (CLI / notebook) there is no folder yet, so make one now
    if out_dir is None:
        out_dir = make_aggregate_dir(multirun_dir, aggregate_name(records))
    else:
        # a folder passed in: make sure it exists (nothing inside it is deleted)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    #-----------------------------------------------------#
    # Save scalers
    #-----------------------------------------------------#
    summary_df = summary_table(records, multirun_dir)

    # save summary table
    summary_df.to_csv(out_dir / "sweep_summary.csv", index=False)

    #-----------------------------------------------------#
    # Save run status: every launched run, failed ones included
    #-----------------------------------------------------#
    status_df = status_table(records)
    status_df.to_csv(out_dir / "sweep_status.csv", index=False)


    #-----------------------------------------------------#
    # Save arrays
    #-----------------------------------------------------#
    arrays_to_save = stack_arrays(records, chosen_arrays)

    # may not want to save arrays
    if len(arrays_to_save) > 1:
        np.savez(out_dir / "arrays.npz", **arrays_to_save)


    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    if "compartments_raw" in arrays_to_save:
        try:
            plot_latent_states_ensemble(
                arrays_to_save,
                show=False,
                save_path=plots_dir / "latent_states_ensemble.png",
            )
        except Exception as exc:  # pylint: disable=broad-except
            print(f"latent_states_ensemble plot skipped: {exc}")
    if "correction_traj" in arrays_to_save:
        try:
            plot_correction_ensemble(
                arrays_to_save,
                show=False,
                save_path=plots_dir / "correction_ensemble.png",
            )
        except Exception as exc:  # pylint: disable=broad-except
            print(f"correction_ensemble plot skipped: {exc}")

    _aggregate_logs(records=records, out_dir=out_dir)

    # nothing printed here: the caller prints the closing box (print_multirun_end), which
    # names every run that did not complete, so none is silently dropped
    return AggregateResult(
        out_dir=out_dir,
        records=records,
        summary=summary_df,
        status=status_df,
        arrays=arrays_to_save,
    )


def aggregate_multirun(
    multirun_dir: str | Path,
    *,
    chosen_arrays: list[str] | None = None,
    out_dir: Path | None = None,) -> AggregateResult:
    """
    Aggregate one local Hydra multirun.

    The aggregate directory is named aggregate_<preset>_<data>_DD_MM_YYYY,
    where preset and data are read from the first completed run's config.
    Safe to run more than once on the same sweep.

    Returns:
        result - AggregateResult; result.out_dir is the folder written,
            result.summary is sweep_summary.csv, result.status is sweep_status.csv

    Args:
        multirun_dir - the sweep folder, e.g. multirun/2026-06-11/12-30-00
            (any folder with numbered run sub-folders works)
        chosen_arrays - npz keys to stack into arrays.npz; default DEFAULT_ARRAYS
        out_dir - the aggregate folder to write into (the callback passes the one it made in
            on_multirun_start); None = make one, see aggregate_records

    Example:
        result = aggregate_multirun("multirun/2026-06-11/12-30-00")
        result.summary.head()
    """
    # Convert the input path into an absolute Path object.
    multirun_dir = Path(multirun_dir).expanduser().resolve()

    ## now we need every run, loaded once (failed runs kept with their status)
    records = load_sweep(multirun_dir)

    return aggregate_records(
        multirun_dir,
        records,
        chosen_arrays=chosen_arrays,
        out_dir=out_dir,   # passed through; None = aggregate_records makes the folder
    )


_LOOKUP_COLS = ["preset", "run_date", "run_time", "path"]

def lookup_dir(
    preset_name: str,
    multirun_root: str | Path = "multirun",
) -> pd.DataFrame:
    """
    Find all aggregated directories for preset_name under multirun_root.

    Searches: multirun_root/YYYY-MM-DD/HH-MM-SS/<preset_name>_aggregate_*

    Returns a DataFrame — one row per match — with columns:
        preset    run_date (YYYY-MM-DD)    run_time (HH-MM-SS)
        path (relative to multirun_root)
    """
    multirun_root = Path(multirun_root).expanduser().resolve()

    if not multirun_root.exists():
        print(f"multirun root not found: {multirun_root}")
        return pd.DataFrame(columns=_LOOKUP_COLS)

    # support both naming conventions:
    #   new: aggregate_{preset_name}_DD_MM_YYYY
    #   old: {preset_name}_aggregate_DD_MM_YYYY
    matches = sorted(
        list(multirun_root.glob(f"*/*/aggregate_{preset_name}_*")) +
        list(multirun_root.glob(f"*/*/{preset_name}_aggregate_*"))
    )

    rows = []
    for match in matches:
        if not match.is_dir():
            continue
        parts = match.relative_to(multirun_root).parts
        rows.append({
            "preset":   preset_name,
            "run_date": parts[0] if len(parts) > 0 else "",
            "run_time": parts[1] if len(parts) > 1 else "",
            "path":     str(match.relative_to(multirun_root)),
        })

    return pd.DataFrame(rows, columns=_LOOKUP_COLS)


def plot_by_train_end(result: AggregateResult, swept_keys: list[str]) -> list[Path]:
    """
    Ensemble plots of a rolling-origin sweep, one set per training cut-off, into
    <aggregate>/plots/. Across cut-offs the predictions have different lengths and don't
    stack (horizon_aggregator leaves preds_raw out); within one cut-off they do. For each
    cut-off k and each other swept axis (e.g. seed), runs coloured by its value:
        trajectory_aggregated_<axis>_train_end_<k>.png             observed vs predicted
        trajectory_aggregated_data_range_<axis>_train_end_<k>.png  y-axis fixed to the data
        loss_aggregated_<axis>_train_end_<k>.png                   training loss against epoch

    Returns:
        saved - the plot files written ([] if the sweep has no train_end column)

    Args:
        result     - the AggregateResult of horizon_aggregator (summary has train_end)
        swept_keys - what the multirun sweeps (sweep_values), e.g. ["experiments.train_end",
                     "experiments.seed"]

    Example:
        zib_talk_cutoffs_node (train_end 15,29,43,57,71 x seed 0-149) -> 5 x 3 plots,
        e.g. loss_aggregated_seed_train_end_71.png with that cut-off's 150 loss curves
    """
    from src.utils.plotting_aggregate import (
        SWEEP_KEY_TO_COLUMN, plot_trajectory_comparison,
        plot_agg_trajectory_comparison_data_range, plot_training_curve_comparison)  # lazy: matplotlib
    summary = result.summary
    if "train_end" not in summary.columns:
        return []
    plots_dir = result.out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # colour by every other swept axis; with train_end the only one, one colour
    columns = [SWEEP_KEY_TO_COLUMN.get(key, key) for key in swept_keys
               if key != "experiments.train_end"]
    columns = [c for c in columns if c is not None and c in summary.columns] or ["train_end"]

    saved = []
    for train_end in sorted(summary["train_end"].dropna().unique()):
        # this cut-off's runs, rows in the same order as the stacked arrays (by run_num)
        sub = (summary[summary["train_end"] == train_end]
               .sort_values("run_num").reset_index(drop=True))
        run_nums = set(sub["run_num"])
        recs = sorted((rec for rec in result.records if rec.run_num in run_nums),
                      key=lambda rec: rec.run_num)
        arrays = stack_arrays(recs, ["ts_raw", "y_raw", "preds_raw", "train/loss"])
        tag = f"train_end_{int(train_end)}"

        for column in columns:
            if "preds_raw" in arrays:
                path = plots_dir / f"trajectory_aggregated_{column}_{tag}.png"
                plot_trajectory_comparison(sub, arrays, group_col=column, y_label="observed",
                                           title=f"Observed vs predicted, cut-off "
                                                 f"{int(train_end)} — grouped by {column}",
                                           show=False, save_path=path)
                range_path = plots_dir / f"trajectory_aggregated_data_range_{column}_{tag}.png"
                plot_agg_trajectory_comparison_data_range(sub, arrays, group_col=column,
                                                          y_label="observed", show=False,
                                                          save_path=range_path)
                saved += [path, range_path]
            if "train_loss" in arrays:
                path = plots_dir / f"loss_aggregated_{column}_{tag}.png"
                plot_training_curve_comparison(sub, arrays, group_col=column,
                                               title=f"Training loss, cut-off "
                                                     f"{int(train_end)} — grouped by {column}",
                                               show=False, save_path=path)
                saved.append(path)
    return saved


def plot_aggregate(result: AggregateResult, swept_keys: list[str]) -> None:
    """
    All ensemble plots of an aggregation, into <aggregate>/plots/: the comparison plots per
    swept axis (plot_comparisons_by_sweep) and, for a rolling-origin sweep, one set per
    cut-off (plot_by_train_end). Called at the end of a multirun and by aggregate_from_cli.
    A plot that fails is skipped (printed); the aggregation still counts.

    Returns:
        None - writes the plots

    Args:
        result     - the AggregateResult
        swept_keys - what the multirun sweeps (sweep_values)
    """
    from src.utils.plotting_aggregate import plot_comparisons_by_sweep  # lazy: matplotlib
    try:
        plot_comparisons_by_sweep(result, swept_keys)
    except Exception as e:  # pylint: disable=broad-except
        print(f"comparison plots skipped: {type(e).__name__}: {e}")
    if "experiments.train_end" in swept_keys:
        try:
            plot_by_train_end(result, swept_keys)
        except Exception as e:  # pylint: disable=broad-except
            print(f"per cut-off plots skipped: {type(e).__name__}: {e}")


def aggregate_from_cli() -> AggregateResult:
    """
    Command line entry point: aggregate one sweep folder by hand.

    Sweeps are aggregated automatically when they finish; use this to redo it,
    e.g. after a Slurm timeout (the automatic step doesn't run then) or for an
    old sweep. It calls the same functions with the same defaults, so the
    output is the same.

    Returns:
        result - AggregateResult of the aggregation
    """
    import argparse
    # allows the python file to take arguements from terminal

    # create a parser object
    parser = argparse.ArgumentParser(
        description="Aggregate one local Hydra multirun."
    )

    # required arguemment
    parser.add_argument(
        "multirun_dir",
        type= str,
        help= "Path to multirun/YYYY-MM-DD/HH-MM-SS",
    )

    # rolling-origin sweeps need the horizon aggregator; left out, it is chosen like the
    # callback does: horizon if experiments.train_end is swept
    parser.add_argument(
        "--aggregator",
        choices=["default", "horizon"],
        default=None,
        help="Which aggregator to call (default: horizon if experiments.train_end is swept).",
    )

    # the aggregate folder the callback made at the start of the multirun (the Slurm job of
    # on_multirun_end passes it); left out, the folder is named from the runs and today's date
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Aggregate folder to write into (default: aggregate_<preset>_<data>_<date>).",
    )

    args = parser.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else None

    # what the sweep varied, from the multirun's own config (preset and command-line sweeps);
    # an old sweep without multirun.yaml gets no comparison plots
    multirun_yaml = Path(args.multirun_dir) / "multirun.yaml"
    swept = sweep_values(OmegaConf.load(multirun_yaml)) if multirun_yaml.exists() else {}

    aggregator = args.aggregator
    if aggregator is None:
        aggregator = "horizon" if "experiments.train_end" in swept else "default"

    if aggregator == "horizon":
        result = horizon_aggregator(args.multirun_dir, out_dir=out_dir)
    else:
        result = aggregate_multirun(args.multirun_dir, out_dir=out_dir)

    # ensemble plots into plots/, as at the end of a multirun
    plot_aggregate(result, list(swept))

    # the same closing box as at the end of a multirun
    print_multirun_end(result)
    return result


if __name__ == "__main__":
    # Command line usage
    #
    # Example:
    #   uv run python -m src.utils.hydra_aggregator multirun/2026-06-11/12-30-00
    #   uv run python -m src.utils.hydra_aggregator multirun/2026-06-11/12-30-00 --aggregator horizon
    #
    # This allows aggregate_multirun to be run from termimnal
    # we want to be able to pass in a multirun dir or path
    # only executes below here if ran in termial
    aggregate_from_cli()
