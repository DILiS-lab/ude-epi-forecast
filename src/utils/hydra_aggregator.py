"""
We want to aggregate a local Hydra multurun

Aim : want to produce an aggregated directory  with a results file that contains one dataset
        of chosen variables across the sub directories and some metadata / config


1) scan_multirun(dir) -> list[Path]
2) find results_fild ( dir) [[ use it on list]]
3) load_one
4) extra chosen stuff row of dict
5) aggregate : two objects   1) summary.csv - scalers
                             2) multirun_results.npz - arrays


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
    1. scalar metrics/config metadata into summary.csv
    2. selected time-series arrays into arrays.npz
    3. plots into aggregate_<name>/plots/
    4. run logs into aggregate_<name>/runs.log

Use aggregate_multirun(...) for ordinary sweeps.
Use horizon_aggregator(...) for rolling forecast-origin sweeps, where
prediction arrays have different lengths and cannot be stacked directly.


"""

from __future__ import annotations
import json
from datetime import date
from pathlib import Path
from typing import Any
from shutil import move, rmtree
import re
import numpy as np
import pandas as pd
from omegaconf import OmegaConf, DictConfig

# local import
from src.utils.load_run import _read_yaml
from src.models.model_utils.ude_consistency import CONSTRUCTIONS
from src.utils.plotting_aggregate import (
    plot_latent_states_ensemble,
    plot_correction_ensemble,
)


# All scalar keys saved by save_run.py. Used as the default chosen_scalars in
# aggregate_multirun; scalar_or_nan returns NaN for any key absent in a run.
CORE_SCALARS: list[str] = [
    # forecast-window error
    "forecast/rmse",
    "forecast/mse",
    "forecast/mae",
    "forecast/rel_rmse",

    # train-window error
    "train/rmse",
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






def horizon_aggregator(multirun_dir: str | Path) -> pd.DataFrame:
    """
    This function is designed for the task of rolling horizon evaluation
    of forecasting
    already have aggregate_multirun function so really this is just
    a wrapper for a specific task


    A typical sweep loops over [seeds] x [train_ends] x [priors].
    train_start is fixed; only train_end changes.

    Adds rolling-origin-specific columns on top of the base aggregation:
      - train_end:        forecast origin (parsed from Hydra overrides)
      - prior:            prior name (parsed from Hydra overrides)
      - train_loss_final: last value of the training loss curve


    the problem is the preds array will be different lengths



    """
    # normalise the path: expand ~ and make absolute
    multirun_dir = Path(multirun_dir).expanduser().resolve()

    # run the base aggregator
    # chosen_scalars: one value per run -> goes into summary.csv columns
    # chosen_arrays:  one array per run -> stacked into arrays.npz

    #  ts_forecast_raw is fixed shape (horizon,) for every run so it stacks cleanly
    #  preds_raw is NOT here because it's variable length (train_end slides)
    horizon_df = aggregate_multirun(
        multirun_dir,
        chosen_scalars=CORE_SCALARS + ["time/split_time"],
        chosen_arrays=["ts_forecast_raw", "train/loss"],
    )

    # the base aggregator stores all Hydra overrides as one string per run
    # e.g. "priors=sir experiments.train_end=25 experiments.seed=4 ..."
    # extract the rolling-origin-specific sweep variables into their own columns
    horizon_df["train_end"] = horizon_df["overrides"].str.extract(r"train_end=(\d+)").astype(int)
    horizon_df["prior"] = horizon_df["overrides"].str.extract(r"priors=(\w+)").fillna(horizon_df["prior"])

    # train/loss is saved as an array (n_epochs,) per run
    # aggregate_multirun stacks these into arrays.npz as train_loss shape (n_runs, n_epochs)
    # [:, -1] takes the last epoch value for each run -> one scalar per run
    agg_dir = sorted([*multirun_dir.glob("aggregate_*"), *multirun_dir.glob("*_aggregate_*")])[-1]
    arrays = np.load(agg_dir / "arrays.npz", allow_pickle=False)
    horizon_df["train_loss_final"] = arrays["train_loss"][:, -1]

    # overwrite summary.csv now that we have the extra columns
    horizon_df.to_csv(agg_dir / "summary.csv", index=False)

    # cross-fold summary: mean +/- std of forecast metrics across train_end folds
    group_cols = ["prior"] if horizon_df["prior"].nunique() > 1 else None
    kfold_cv_summary(horizon_df, agg_dir, group_cols=group_cols)

    # -----------------------------------------------------------------
    # Build a predictions DataFrame on a common integer time grid.
    #
    # preds_raw is variable length (train_end slides)
    # Instead: place each run's predictions at the correct day indices,
    # NaN everywhere else.
    #
    # Result shape: (n_runs, max_t+1)
    #   rows  = run_num (0, 1, 2, ...)
    #   cols  = day index (0, 1, ..., max_t)
    #   value = model prediction at that day, NaN if outside run window
    #
    # Since this is an expanding window sweep, the highest-numbered run
    # directory has the largest train_end -> longest ts_raw -> max_t.
    # -----------------------------------------------------------------
    run_dirs = scan_multirun_subdirs(multirun_dir)

    # get max_t from the last successful run (largest train_end that didn't fail)
    last_arrays = None
    for run_dir in reversed(run_dirs):
        try:
            _, last_arrays, _, _ = load_one_run(run_dir)
            break
        except FileNotFoundError:
            continue
    if last_arrays is None:
        raise RuntimeError("No successful runs found in multirun directory")
    max_t = int(last_arrays["ts_raw"].astype(int)[-1])

    full_grid = list(range(max_t + 1))
    pred_df = pd.DataFrame(np.nan, index=[int(r.name) for r in run_dirs], columns=full_grid)

    for run_dir in run_dirs:
        try:
            _, run_arrays, _, _ = load_one_run(run_dir)
        except FileNotFoundError:
            continue
        ts    = run_arrays["ts_raw"].astype(int) # index
        preds = run_arrays["preds_raw"]
        for t, p in zip(ts.tolist(), preds.tolist()):
            pred_df.loc[int(run_dir.name), t] = float(p)

    pred_df.to_csv(agg_dir / "predictions_grid.csv")

    return horizon_df


def kfold_cv_summary(
    horizon_df: pd.DataFrame,
    agg_dir: Path,
    group_cols: list[str] | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """
    Collapse the per-fold rows of horizon_df (one row per train_end) into
    mean +/- std across folds, optionally grouped by group_cols (e.g.
    ["prior"] if more than one prior was swept alongside train_end).

    Writes cv_summary.csv to agg_dir and returns it.

    aggregate rolling-origin runs into a cross-validation-style summary.

    Important:
        metrics must refer to columns in summary.csv, not raw .npz keys.
        All metric names use underscores (e.g. "forecast_rel_rmse"), not slashes.
    """
    if metrics is None:
        metrics = ["forecast_rmse", "forecast_rel_rmse", "forecast_mae"]

    if group_cols:
        cv_df = horizon_df.groupby(group_cols)[metrics].agg(["mean", "std"])
        cv_df.columns = [f"{metric}_{stat}" for metric, stat in cv_df.columns]
        cv_df["n_folds"] = horizon_df.groupby(group_cols).size()
        cv_df = cv_df.reset_index()
    else:
        stats = horizon_df[metrics].agg(["mean", "std"])
        cv_df = pd.DataFrame({
            f"{metric}_{stat}": [stats.loc[stat, metric]]
            for metric in metrics for stat in ["mean", "std"]
        })
        cv_df.insert(0, "n_folds", len(horizon_df))

    cv_df.to_csv(agg_dir / "cv_summary.csv", index=False)
    return cv_df


def finite_fraction_summary(
    horizon_df: pd.DataFrame,
    agg_dir: Path,
    group_cols: list[str],
    n_expected_per_group: int,
    metric: str = "forecast_rel_rmse",
) -> pd.DataFrame:
    """
    Fraction of expected runs per group that both exist and have a finite
    `metric` -- catches two distinct failure modes the same way:

      - present but non-finite (run completed, metric is NaN/inf)
      - entirely missing (run_experiment raised, save_run was never called,
        so no .npz exists and the row never reached horizon_df at all)

    n_expected_per_group must be passed explicitly (e.g. the number of seeds
    swept) rather than inferred from group size, since missing runs are by
    definition absent from horizon_df and would otherwise be invisible.

    Writes finite_fraction_summary.csv to agg_dir and returns it.
    """
    def _finite_fraction(group: pd.DataFrame) -> float:
        return np.isfinite(group[metric]).sum() / n_expected_per_group

    frac = horizon_df.groupby(group_cols).apply(_finite_fraction, include_groups=False)
    frac_df = frac.rename("finite_fraction").reset_index()
    frac_df.to_csv(agg_dir / "finite_fraction_summary.csv", index=False)
    return frac_df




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


def find_results_file(run_dir: Path, pattern: str = "*_results.npz")-> Path:
    """
    We set it so the file is of the pattern: <preset>_<model>_results.npz
    so we need to search  using *_results.npz
    this finds one file!
    """
    # not recursive
    matches = sorted(run_dir.glob(pattern))

    if len(matches) == 0:
        raise FileNotFoundError(f"No {pattern} found in {run_dir}")
    results_path = matches[0]
    return results_path



def find_hydra_metadata_dir(run_dir : Path)-> Path:
    """
    hydra metadata stored in hydra_config/config.yaml
    but online it says
    .hydra/config.yaml
    """
    candidates = [
        run_dir / "hydra_config",
        run_dir / ".hydra",
    ]

    for candidate in candidates:
        cfg_path = candidate / "config.yaml"
        if cfg_path.exists():
            return candidate

    raise FileNotFoundError(
        f"No Hydra config.yaml found in {run_dir}. "
        f"Tried: {[str(c / 'config.yaml') for c in candidates]}"
    )


def load_one_run(run_dir: Path,
                 )-> tuple[DictConfig, dict[str, np.ndarray], list[str], dict]:
    """
    We load one run, this can be looped over .

    loads:  1) .hydra/config.yaml
            2) .hydra/overrides.yaml   [ command line overrides]
            3) *_results.npz

    Returns

    cfg : OmegaConf DictConfig - full cfg for this run
    arrays: Dict of what is saved
    overrides : list of command line overrides used in this run


    must have config.yaml for hyperpara / run
    must have results.npz
    """
    run_dir = Path(run_dir).expanduser().resolve()

    # hydra_dir = run_dir/".hydra"
    hydra_dir = find_hydra_metadata_dir(run_dir)
    cfg_path = hydra_dir/"config.yaml"
    overrides_path = hydra_dir/"overrides.yaml"




    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing Hydra config: {cfg_path}")

    cfg = OmegaConf.load(cfg_path)

    hydra_yaml_path = hydra_dir / "hydra.yaml"
    choices: dict = {}
    if hydra_yaml_path.exists():
        hydra_meta = _read_yaml(hydra_yaml_path)
        choices = (hydra_meta or {}).get("hydra", {}).get("runtime", {}).get("choices", {})

    ### store what was overwritten ( e.g. multirun var but also maybe save/plot)
    overrides = []
    if overrides_path.exists():
        overrides_raw = _read_yaml(overrides_path)
        overrides = overrides_raw if isinstance(overrides_raw, list) else [str(overrides_raw)]


    results_path = find_results_file(run_dir)

    # allow_pickle=False means only load arrays not arbitrary objects
    with np.load(results_path, allow_pickle=False) as npz_file:
        arrays : dict[str, np.ndarray]= {}
        for key in npz_file.files:
            arrays[key] = npz_file[key]

    return cfg, arrays, overrides, choices



def make_aggregate_dir(multirun_dir: Path, new_dir_name: str = "multirun") -> Path:
    """
    Create aggregate_<new_dir_name>_DD_MM_YYYY inside multirun_dir.
    If it already exists, delete it and recreate fresh.
    """
    date_str = date.today().strftime("%d_%m_%Y")
    out_dir = multirun_dir / f"aggregate_{new_dir_name}_{date_str}"
    if out_dir.exists():
        rmtree(out_dir)
    out_dir.mkdir(parents=True)
    return out_dir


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
#   2. scalar outputs: forecast_rmse, forecast_rel_rmse, final epoch, etc.


def extract_scalar_row(
    *,
    repo_root,
    run_dir: Path,
    cfg: DictConfig,
    arrays: dict[str, np.ndarray],
    overrides: list[str],
    chosen_scalars: list[str],
    choices: dict | None = None,
) -> dict[str, Any]:
    """
    Want a summary of multirun object
    just scalers.
    Each run will add one row

    NOTE: takes in a list of chosen scalers to store

    Non-scalar arrays are not stored here. They are handled separately in
        arrays.npz by aggregate_multirun(...).
    """
    relative_run_dir = run_dir.relative_to(repo_root)
    # repo_root = multirun_dir.parents[2]
    # relative_run_dir = run_dir.relative_to(repo_root)


    # Non-scalar arrays are not stored here. They are handled separately in
    # arrays.npz by aggregate_multirun(...).
    row: dict[str, Any] = {
        "run_num": int(run_dir.name),
        "run_dir": str(relative_run_dir),

        "preset_name": str(_select(cfg, "preset_name")),
        "model": str(_select(cfg, "architecture.name", default=(choices or {}).get("architecture", "none"))),
        "model_family": str(_select(cfg, "architecture.family")),
        "prior": str(_select(cfg, "priors.name", default=(choices or {}).get("priors", "none"))),
        "data": str(_select(cfg, "data.name")),
        "y_scaler": str(_select(cfg, "data.modelling_space.y_scaler")),
        "training": str(_select(cfg, "training.name")),
        "num_epochs": int(_select(cfg, "training.num_epochs", default=-1)),
        "lr": _learning_rate(cfg),
        "seed": int(_select(cfg, "experiments.seed", default=-1)),

        # ODE initialisation (configs/ode_init/): the method, which table (ode_init_seed) and
        # which row of it this run started from (multistarts; table in the sweep folder,
        # ode_init_<prior>.csv). -1 where the method has none, "none" for runs from before ode_init.
        "ode_init_method": str(_select(cfg, "ode_init.method")),
        "ode_init_seed": int(_select(cfg, "ode_init.ode_init_seed", default=-1)),
        "ode_init_row": int(_select(cfg, "ode_init.row", default=-1)),

        **_construction_columns(cfg),
        "link": _run_info(run_dir).get("link", "unknown"),
        "loss": str(_select(cfg, "training.loss")),

        "overrides": " ".join(overrides),
    }

    # MLP-NODE hyperparameters.
    if _select(cfg, "architecture.mlp") not in (None, "none"):
        row["width_size"] = int(cfg.architecture.mlp.width_size)
        row["depth"] = int(cfg.architecture.mlp.depth)

    if _select(cfg, "architecture.model.alpha_nn") not in (None, "none"):
        row["alpha_nn"] = float(cfg.architecture.model.alpha_nn)

    # Which alpha vector the model actually used (resolves alpha_process or alpha_derivs
    # depending on architecture, so it's unambiguous when comparing across sweep arms).
    row["alpha_active"] = str(_select(cfg, "architecture.model.alpha", default="none"))

    # Scalar result metrics from the .npz file.
    for key in chosen_scalars:
        clean = key.replace("/", "_")
        row[clean] = scalar_or_nan(arrays, key)

    row["train_time_s"] = _parse_training_time(run_dir)

    return row



def move_plots(
        *,
        summary_df: pd.DataFrame,
        repo_root,
        out_dir: Path,
        plot_pattern: str = "*.png",)-> None:
    """
    want a function to MOVE all the plots from the sub dirs and move them to the
    aggregated folder

    # directory structure:
    multirun/YYYY-MM-DD/HH-MM-SS/
        0/
            plots/
                master_panel_<model>.png

        etc

    want to have
     multirun/YYYY-MM-DD/HH-MM-SS/aggregate_<new_dir_name>/
        summary.csv
        arrays.npz
        plots/
            run_0_master_panel<model>.png
            run_1_master_panel<model>.png

    want only successful runs
    """

    aggregate_plots_dir = out_dir / "plots"
    aggregate_plots_dir.mkdir(parents=True, exist_ok=True)

    # loop over summary.csv
    for _, row in summary_df.iterrows():
        # want run number
        run_num = int(row["run_num"])

        # dir within a run
        run_dir = Path(repo_root/ str(row["run_dir"]))

        # plots dir within sub dir
        source_plots_dir = run_dir / "plots"

        if not source_plots_dir.exists():
            # if there are no plot dir in the subdirs pass
            # eventually may want to replace with a config
            continue

        # find all the plots ( glob searches for filenames matching plot_pattern)
        plot_paths :list[Path] = sorted(source_plots_dir.glob(plot_pattern))

        # now we do the move

        for plot_path in plot_paths:

            # we need to rename them prefix with run_num
            new_name_prefix = f"run_{run_num}_{plot_path.name}"

            # new full path to plots
            target_destination = aggregate_plots_dir / new_name_prefix

            # finally move the file from old path to new path
            move(str(plot_path), str(target_destination))


















def _aggregate_logs(
        *,
        summary_df: pd.DataFrame,
        repo_root: Path,
        out_dir: Path,
        log_filename: str = "run.log",
) -> None:
    """
    Concatenates run.log from each numbered subdir into
    aggregate_<name>/runs.log, separated by a header per run. Copies, not
    moves -- aggregate_multirun() routinely gets called more than once over
    the same sweep dir (re-running a notebook cell, re-aggregating for
    diagnostics), and a prior move-not-copy behaviour here meant the second
    pass found run.log already gone, silently NaN-ing out train_time_s.
    """
    out_log = out_dir / "runs.log"
    with open(out_log, "w", encoding="utf-8") as combined:
        for _, row in summary_df.iterrows():
            run_num = int(row["run_num"])
            run_dir = Path(repo_root / str(row["run_dir"]))
            log_path = run_dir / log_filename
            combined.write(f"\n{'='*60}\n")
            combined.write(f"  Run {run_num} | model={row['model']} | data={row['data']}\n")
            combined.write(f"{'='*60}\n\n")
            if log_path.exists():
                combined.write(log_path.read_text(encoding="utf-8"))
            else:
                combined.write(f"[no {log_filename} found]\n")





def aggregate_multirun(
    multirun_dir: str | Path,
    *,
    chosen_scalars: list[str] | None = None,
    chosen_arrays: list[str] | None = None,) -> pd.DataFrame:
    """
    Aggregate one local Hydra multirun.

    The aggregate directory is named <preset_name>_aggregate_DD_MM_YYYY,
    where preset_name is read from the first run's config.

    Saves:
        <preset_name>_aggregate_DD_MM_YYYY/summary.csv
        <preset_name>_aggregate_DD_MM_YYYY/arrays.npz    if chosen_arrays is non-empty
    """

    # Convert the input path into an absolute Path object.
    multirun_dir = Path(multirun_dir).expanduser().resolve()
    repo_root = multirun_dir.parents[2]

    #-----------------------------------------------#
    # Decide what we want to store
    #-----------------------------------------------#
    if chosen_scalars is None:
        chosen_scalars = CORE_SCALARS + ["forecast/mse"]

    if chosen_arrays is None:
        chosen_arrays = [
            "train/loss"
        ]

    ## now we need a list of all the subdirs
    run_dirs = scan_multirun_subdirs(multirun_dir)

    # derive directory name from preset_name — try config first, fall back to overrides
    dir_name = "multirun_results"
    for run_dir in run_dirs:
        try:
            cfg, _, overrides, _ = load_one_run(run_dir)
            preset = str(getattr(cfg, "preset_name", None) or "")
            if not preset:
                # fallback: parse "presets=xxx" from the Hydra overrides list
                preset = next(
                    (o.split("=", 1)[1] for o in overrides if o.startswith("presets=")),
                    "multirun_results",
                )
            data_name = _select(cfg, "data.name")
            if data_name and data_name != "none":
                dir_name = f"{preset}_{data_name}"
            else:
                dir_name = preset
            break
        except Exception:  # skip any broken/incomplete run
            continue

    out_dir = make_aggregate_dir(multirun_dir, dir_name)

    #-----------------------------------------------#
    # store aggregated data
    #-----------------------------------------------#

    # row e.g.
    # [ {"run_num" : 0, "seed": 0, "forecast_rel_rmse" : 0.4}]

    rows: list[dict[str, Any] ] = []

    stacked_arrays: dict[str, list[np.ndarray]] = {
        key: [] for key in chosen_arrays
    }

    # store which saved ( just in case )
    valid_run_nums: list[int] = []
    count = 0


    #-----------------------------------------------------#
    # Save scalers
    #-----------------------------------------------------#
    for run_dir in run_dirs:
        count += 1
        try:   # loop through and aggregate
            cfg, arrays, overrides, choices = load_one_run(run_dir)
        except FileNotFoundError:
            print(f"skipping run {count} — no results file")

            continue

        # make one scalar row for summary.csv
        row = extract_scalar_row(
            repo_root=repo_root,
            run_dir=run_dir,
            cfg=cfg,
            arrays=arrays,
            overrides=overrides,
            chosen_scalars=chosen_scalars,
            choices=choices,
        )
        rows.append(row) # store
        valid_run_nums.append(int(run_dir.name)) # worked


        # collect chosen arrays
        for key in chosen_arrays:
            if key in arrays:
                stacked_arrays[key].append(np.asarray(arrays[key]))

    ## Convert the list of row dictionaries into a pandas table
    summary_df = pd.DataFrame(rows)

    num_runs    = len(summary_df)
    time_taken  = summary_df["train_time_s"].sum() if "train_time_s" in summary_df.columns else float("nan")

    # save summary table
    summary_df.to_csv(out_dir / "summary.csv", index=False)




    #-----------------------------------------------------#
    # Save arrays
    #-----------------------------------------------------#
    # Shape (n_runs, T) if each run has same T.
    arrays_to_save: dict[str, np.ndarray] = {
        "run_num": np.asarray(valid_run_nums, dtype=int)
    }


    # only want to store the chosen time series of the dataset once
    # for horizon scans we probably just want to store the boundary point/index
    store_once_keys = {"ts_raw", "grid_ts_raw", "y_raw", "correction_active_idx"}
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
        if key in store_once_keys:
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
            # If shapes differ, skip for now
            print(f"On {stacked_array_count} Skipping array {key!r}: shapes do not match")

    # may not want to save arrays
    if len(arrays_to_save) > 1:
        np.savez(out_dir / "arrays.npz", **arrays_to_save)


    move_plots_enabled: bool = True
    if move_plots_enabled:
        move_plots(
            summary_df=summary_df,
            repo_root=repo_root,
            out_dir=out_dir,
            plot_pattern="*.png",
        )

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

    _aggregate_logs(summary_df=summary_df, repo_root=repo_root, out_dir=out_dir)

    print(f"Aggregate multirun: {num_runs} runs, total training time {time_taken:.1f}s  →  {out_dir.name}/")
    return summary_df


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




if __name__ == "__main__":
    # Command line usage
    #
    # Example:
    #   uv run python src/utils/hydra_aggregator.py \
    #       multirun/2026-06-11/12-30-00
    #
    # This is intentionally separate from run_forecast.py:
    # aggregation should happen only after the full Hydra multirun has finished.



    # This allows aggregate_multirun to be run from termimnal
    # we want to be able to pass in a multirun dir or path
    # only executes below here if ran in termial

    import argparse
    # allows the python file to take arguements from terminal

    # python src/utils/hydra_aggregator.py multirun/YYYY-MM-DD/HH-MM-SS --name sweep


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

    args = parser.parse_args()

    summary_df = aggregate_multirun(
        args.multirun_dir,
        chosen_scalars=None,   # uses CORE_SCALARS (all scalar metrics)
        chosen_arrays=[
            "ts_raw",
            "preds_raw",
            "train/loss",
        ],
    )


    # Print the first 20 rows.
    print(summary_df.head(5))