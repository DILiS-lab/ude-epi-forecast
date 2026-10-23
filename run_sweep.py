"""
Thin wrapper to incorporate auto aggegration after a hydra multirun (which works like a sweep)



1. Run a Hydra preset as a multirun.     ( sweep using run_forecast.py)
    - generates a new directory at root/multirun/<date>/<time>
    - each individual run generates a new numbered sub-directory


2. Aggregate the resulting multirun directory.  (aggregate_multirun.py)

    - generates a new directory in root/multirun/<date>/<time>/
    - which moves ; 1) log file
                    2)  plots
    - makes a dataframe containing
                    1) chosen scalar measures
                    2) label



NOTE: there are two main aggregator functions

1) aggregate multirun
2) horizon_aggregator


The most recently created directory under multirun/ is used for aggregation.
# see src/utils/hydra_aggregator.py for more details

3. Optionally build plots from the aggregate, one flag per plot (see PLOT_REGISTRY).
    - each flag takes the summary.csv column to group runs by
    - plots are saved to <aggregate dir>/plots/

Example:
    uv run python run_multirun_aggregate.py presets=prior_scan
    uv run python run_sweep_aggregate.py presets=rolling_origin_test --aggregator horizon
    uv run python run_sweep.py presets=z0_selfcheck --trajectory y_scaler

"""

from __future__ import annotations
import argparse  # for cli/terminal arg parsing
import os
import re
import subprocess # for launching
import sys
from pathlib import Path
import logging
import numpy as np
import pandas as pd

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # must be set before JAX is imported in workers
logging.getLogger("mlflow").setLevel(logging.WARNING)
logging.getLogger("jax").setLevel(logging.WARNING)

# local imports
from src.utils.hydra_aggregator import CORE_SCALARS, aggregate_multirun, horizon_aggregator
from src.utils.plotting_aggregate import plot_trajectory_comparison



# NOTE: Not the hydra main function
# can used to be in a subdirectory just change the parents index
# currently at root

PROJECT_ROOT = Path(__file__).resolve().parents[0]


def _count_sweep_jobs(overrides: list[str]) -> int | None:
    """Count total jobs by multiplying choice() sizes in the preset's sweeper params."""
    preset = next((o.split("=", 1)[1] for o in overrides if o.startswith("presets=")), None)
    if preset is None:
        return None
    preset_path = PROJECT_ROOT / "configs" / "presets" / f"{preset}.yaml"
    if not preset_path.exists():
        return None
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(preset_path)
    params = OmegaConf.select(cfg, "hydra.sweeper.params")
    if params is None:
        return None
    total = 1
    for v in params.values():
        # sweeper params are written either as choice(a,b) or as a plain a,b list
        m = re.match(r"choice\((.+)\)", str(v))
        values = m.group(1) if m else str(v)
        total *= len([x.strip() for x in values.split(",")])
    return total



#-----------------------------------------------------#
# Plots built from the aggregate, one CLI flag each
#-----------------------------------------------------#
# Each builder takes the aggregate (summary_df, arrays), the summary.csv column to
# group runs by, and the directory to save into.

def _plot_trajectory(summary_df: pd.DataFrame,
                     arrays: dict[str, np.ndarray],
                     group_col: str,
                     plots_dir: Path) -> Path:
    """Observed vs predicted trajectories, one colour per value of group_col."""
    save_path = plots_dir / f"trajectory_by_{group_col}.png"
    plot_trajectory_comparison(
        summary_df,
        arrays,
        group_col=group_col,
        y_label="observed",
        show=False,
        save_path=save_path,
    )
    return save_path


# flag name (--<name> GROUP_COL) -> plot builder
PLOT_REGISTRY = {
    "trajectory": _plot_trajectory,
}



def parse_args() -> argparse.Namespace:
    """
    This is used to define the CLI arguement
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra overrides passed to run_forecast.py, e.g. presets=prior_scan",
    )

    parser.add_argument(
        "--aggregator",
        ## there are two aggregation functions which may be called; default
        choices=["default", "horizon"],
        default="default",
        help="Which existing aggregator to call.",
    )

    # one optional flag per registered plot, e.g. --trajectory y_scaler
    for name in PLOT_REGISTRY:
        parser.add_argument(
            f"--{name}",
            metavar="GROUP_COL",
            default=None,
            help=f"Build the {name} plot, grouping runs by this summary.csv column.",
        )

    return parser.parse_args()


def run_forecast(overrides: list[str]) -> None:
    """
    Launches `python run_forecast.py <overrides>` as a subprocess.

    If run_forecast.py itself stops (non-zero exit code), exits run_sweep.py with a one-line
    message instead of a traceback: the reason is already printed above, and there is nothing
    to aggregate.

    Returns:
        None
    Args:
        overrides - Hydra overrides passed on to run_forecast.py, e.g. ["presets=basic_run"]
    """
    cmd = [sys.executable, "run_forecast.py", *overrides]

    n_jobs = _count_sweep_jobs(overrides)
    jobs_str = f"  ({n_jobs} jobs)" if n_jobs is not None else ""
    display = "python run_forecast.py " + " ".join(overrides)
    print(f"\nRunning: {display}{jobs_str}")
    print("-" * min(len(display) + len(jobs_str) + 9, 80))

    result = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    if result.returncode != 0:
        # the sweep itself stopped (e.g. a config error); the reason is printed above.
        # Single jobs that fail don't land here: run_forecast.py catches those and carries on.
        sys.exit(f"\nrun_forecast.py stopped (exit code {result.returncode}), see above: "
                 f"nothing to aggregate.")
    print("\n" + "=" * 60 + "\n")


def find_latest_multirun_dir() -> Path:
    """
    Returns the most recently launched multirun directory.

    NOTE: this used to sort by (date_name, time_name) lexicographically,
    relying on Hydra's default YYYY-MM-DD/HH-MM-SS naming. That breaks for
    any preset that customises hydra.sweep.dir (e.g. the *_slurm presets,
    which prefix the time folder with the preset name) -- a plain "16-05-14"
    sorts *before* "parameter_rolling_origin_slurm_14-46-37" lexicographically
    even though it's chronologically almost an hour later, since digits sort
    before letters. That silently aggregated the wrong (older) sweep.

    Uses each sweep dir's multirun.yaml mtime instead -- written once at
    launch and never touched again (unlike the sweep dir itself, which gets
    its mtime bumped every time it's re-aggregated).
    """
    multirun_root = PROJECT_ROOT / "multirun"

    # multirun/<date>/<time>/ -> glob("*/*") matches every <date>/<time> pair
    candidates = multirun_root.glob("*/*")

    # keep only directories (skip stray files such as .gitkeep)
    run_dirs = [path for path in candidates if path.is_dir()]

    def _launch_time(path: Path) -> float:
        marker = path / "multirun.yaml"
        return marker.stat().st_mtime if marker.exists() else path.stat().st_mtime

    latest_dir = max(run_dirs, key=_launch_time)

    return latest_dir




def run_aggregator(multirun_dir: Path, aggregator: str) -> None:
    rel = multirun_dir.relative_to(PROJECT_ROOT / "multirun").parts
    print(f"\nAggregating: multirun/{'/'.join(rel)}")

    if aggregator == "horizon":
        horizon_aggregator(multirun_dir)
    else:
        aggregate_multirun(
            multirun_dir,
            chosen_scalars=CORE_SCALARS + [
                "forecast/mse",
                "forecast_peak/diff_idx",
                "forecast_peak/rel_diff",
                "time/split_time",
            ],
            chosen_arrays=[
                "ts_raw",
                "y_raw",
                "preds_raw",
                "train/loss",
                "compartments_raw",
                "correction_traj",
                "base_values_traj",
                "correction_labels",
                "correction_active_idx",
            ],
        )


def find_latest_aggregate_dir(multirun_dir: Path) -> Path:
    """
    Returns the aggregate directory most recently written inside multirun_dir.
    Uses mtime for the same reason as find_latest_multirun_dir: names don't sort by time.
    """
    candidates = [path for path in multirun_dir.glob("*aggregate_*") if path.is_dir()]
    return max(candidates, key=lambda path: path.stat().st_mtime)


def run_plots(multirun_dir: Path, requested: dict[str, str]) -> None:
    """
    Builds each requested plot from the aggregate's summary.csv and arrays.npz.
    requested: flag name -> group column, e.g. {"trajectory": "y_scaler"}
    """
    agg_dir = find_latest_aggregate_dir(multirun_dir)
    summary_df = pd.read_csv(agg_dir / "summary.csv")
    with np.load(agg_dir / "arrays.npz", allow_pickle=False) as npz_file:
        arrays = dict(npz_file)

    plots_dir = agg_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for name, group_col in requested.items():
        if group_col not in summary_df.columns:
            raise ValueError(
                f"--{name} {group_col}: no such column in summary.csv. "
                f"Available: {sorted(summary_df.columns)}"
            )
        save_path = PLOT_REGISTRY[name](summary_df, arrays, group_col, plots_dir)
        print(f"Saved {name} plot → {save_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    args = parse_args()

    run_forecast(args.overrides)
    multirun_dir = find_latest_multirun_dir()
    run_aggregator(multirun_dir, args.aggregator)

    requested = {
        name: getattr(args, name)
        for name in PLOT_REGISTRY
        if getattr(args, name) is not None
    }
    if requested:
        run_plots(multirun_dir, requested)


if __name__ == "__main__":
    main()
