"""
Simple saving saving function

What one run writes into its own folder (run_dir, made by Hydra):
    run_info.json                  - what produced the run (git, versions, device, time),
                                     plus link, start, status, error, resources (added by main.py)
    uncommitted.diff               - local edits to tracked files at run time
    <preset>_<model>_results.npz   - training history + chosen metrics and arrays
    run_summary.csv                - one row: what ran, how it started, how it ended (its row of
                                     sweep_summary.csv; written by hydra_aggregator.write_run_summary)
    fail_traceback.log             - only if the run failed: the full traceback


## List of functions (in file order)

1) get_uncommitted_diff - save `git diff HEAD`
2) get_run_info -  json: run info
3) update_run_info - used for status, error, resources
4) _standardise_name -
5) save_run - writes <preset>_<model>_results.npz = history + analysis
"""
# pylint: disable=trailing-whitespace
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path   # file system directory paths
from typing import Any
from importlib.metadata import distributions
import platform
import datetime
import json
import numpy as np  # saving arrays to .npz
from omegaconf import DictConfig
import jax


def get_uncommitted_diff()-> str:
    """
    We want to store the differences from the committed work
    this could be particular choices like running basic_run but with a different ODE
    chosen in the preset.

    Changes can be rebuilt (`git apply uncommitted.diff`).

    Command-line overrides (e.g. `priors=sir`) are not in it; Hydra saves those
    in hydra_config/overrides.yaml. Untracked files are not in it either; their
    names are in run_info.json's uncommitted_changes. Binary files (e.g. PDFs)
    appear only as "Binary files ... differ".

    Returns:
    diff - the patch text; "" means the run used exactly the commit
    """
    # `git diff HEAD` prints every change to tracked files since the last
    # commit, staged or not, as a patch.
    diffs = subprocess.run(["git", "diff", "HEAD"],
                                capture_output=True, text=True, check=False)

    return diffs.stdout

def get_run_info() -> dict:
    """
    Record what produced the run;
    git branch, commit and uncommitted changes,
    Python and package versions,
    environment, device and start time.

    Returns:
    run_dict - dict written to run_info.json, with keys
        branch              - current git branch ("" if detached)
        commit              - full ID of the checked-out commit
        uncommitted_changes - one `git status --porcelain` line per changed or
                              untracked file, e.g. " M main.py"; [] if clean
        device              - JAX device kind, e.g. "cpu"
        start_time          - time the run started, e.g. "2026-10-16T14:02:11"
        python              - Python version
        environment         - name of the Python environment, e.g. ".venv"
        host                - Slurm node name, or "local_or_not_slurm"
        slurm_job_id        - id from cluster
        operating system    - OS or UNIX etc
        packages            - sorted "name==version" of every installed package
    """
    # git branch --show-current
    branch = subprocess.run(["git", "branch", "--show-current"],
                            capture_output=True, text=True, check=False)
    # `git rev-parse HEAD` prints the full ID of the commit that is checked out.
    # capture_output=True keeps the output instead of printing it; text=True returns it as a string.
    commit_id = subprocess.run(["git", "rev-parse", "HEAD"],
                               capture_output=True, text=True, check=False)

    # `git status --porcelain` prints one short line per changed or untracked file,
    # e.g. " M main.py" (modified) or "?? prior_sweep.yaml" (untracked).
    # Nothing printed = the code is exactly the commit.
    status = subprocess.run(["git", "status", "--porcelain"],
                            capture_output=True, text=True, check=False)

    # python version
    python_version = platform.python_version()

    # versions of packages used to produce a run
    # distributions() - installed packages in python
    package_versions = []
    for d in distributions():
        package_versions.append(f"{d.metadata['Name']}=={d.version}")
    package_versions.sort()

    # device it was ran on
    device = jax.devices()[0].device_kind

    # env e.g. .venv or conda env etc
    environment = Path(sys.prefix).name

    # time the run started
    start_time = datetime.datetime.now().isoformat(timespec="seconds")

    # where it ran: on Slurm the node and job ID (to find the job's log);
    # otherwise (laptop, or a cluster with another scheduler) just "local_or_not_slurm",
    # not the hostname, which can contain personal names
    slurm_job = os.environ.get("SLURM_JOB_ID")
    host = os.environ.get("SLURMD_NODENAME", "unknown") if slurm_job else "local_or_not_slurm"

    # operating system, e.g. "macOS-14.6-arm64-arm-64bit" or "Linux-5.14...-x86_64"
    operating_system = platform.platform()

    run_dict = {"branch" : branch.stdout.strip(),
                "commit": commit_id.stdout.strip(),
                "uncommitted_changes":status.stdout.splitlines(),
                "device": device,
                "start_time": start_time,
                "python": python_version,
                "environment": environment,
                "host": host,
                "slurm_job_id": slurm_job,          # None locally
                "operating_system": operating_system,
                "packages": package_versions,
                }

    return run_dict


def update_run_info(run_dir: Path, **fields: Any) -> None:
    """
    Add or replace top-level fields in run_dir/run_info.json, keeping everything else.
    Creates the file if the run failed before run_info.json was first written.

    Args:
        run_dir - the run's folder
        fields - keys and values to set, e.g. resources={...} or status="failed"

    Example:
        update_run_info(run_dir, resources={"wall_time_s": 12.3})
    """
    info_path = Path(run_dir) / "run_info.json"
    info: dict[str, Any] = {}
    if info_path.exists():
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
    info.update(fields)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)



def _standardise_name(x: str) -> str:
    return x.lower().replace(" ", "_").replace("/", "_")


def save_run(*,
            cfg: DictConfig,
            history: dict[str, Any],
            analysis: dict[str, Any],
            run_dir: Path,)-> None:
    """
    Uses Hydra for efficient storage of experiment results
    - run_dir is the directory generated by Hydra duirng an experiment
    (HydraConfig.get().runtime.output_dir)

    Path -  absolute / relative Path to the saved .npz file
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    model_name = _standardise_name(str(cfg.architecture.name))
    preset = _standardise_name(str(getattr(cfg, "preset_name","run")))
    filename=f"{preset}_{model_name}_results.npz"

    store: dict[str, Any]= {}

    keys_to_save = {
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
        "train/r2",

        # generalisation gap: train error / forecast error
        "generalisation/rmse",
        "generalisation/mse",
        "generalisation/mae",
        "generalisation/rel_rmse",

        # peak timing/magnitude: observed vs predicted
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

        # arrays
        "preds_raw",
        "compartments_raw",        # on the solver grid, against grid_ts_raw
        "ts_raw",
        "grid_ts_raw",             # solver grid in days (compartments, corrections, preds_grid_raw)
        "preds_grid_raw",          # prediction map on every grid day, for plots
        "y_raw",
        "ts_forecast_raw",
        "preds_std_raw",   # UQ: predictive std from the observation model (noise=...)
        "noise_family",    # observation model family ("none" without one), see observation_models.py
        "correction_traj",         # applied correction (corrected - base) at each active index;
                                   #   base_values_traj + correction_traj == the corrected object
        "correction_active_idx",   # which flows/params/derivs each correction column corresponds to
        "base_values_traj",        # raw/uncorrected value at each active index, same shape as correction_traj
        "correction_labels",       # human-readable name per active index (e.g. "beta", "process_0")
        "y_scale",                 # target_scaler.max_val, needed to convert scaled corrections to physical units
    }


    # saving all of history ( from training )
    for k, v in history.items():
        store[k] = np.asarray(v)

    for k, v in analysis.items():
        if k in keys_to_save:
            store[k] = np.asarray(v)


    np.savez(run_dir / filename, **store)
    return
