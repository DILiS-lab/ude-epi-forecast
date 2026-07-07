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

Example:
    uv run python run_multirun_aggregate.py presets=prior_scan
    uv run python run_sweep_aggregate.py presets=rolling_origin_test --aggregator horizon

"""

from __future__ import annotations
import argparse  # for cli/terminal arg parsing
import os
import re
import subprocess # for launching
import sys
from pathlib import Path
import logging

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # must be set before JAX is imported in workers
logging.getLogger("mlflow").setLevel(logging.WARNING)
logging.getLogger("jax").setLevel(logging.WARNING)

# local imports
from src.utils.hydra_aggregator import CORE_SCALARS, aggregate_multirun, horizon_aggregator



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
        m = re.match(r"choice\((.+)\)", str(v))
        if m:
            total *= len([x.strip() for x in m.group(1).split(",")])
    return total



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

    return parser.parse_args()


def run_forecast(overrides: list[str]) -> None:
    """
    Launchs:  `python run_forecast.py <overrides>` as a subprocess
    """
    cmd = [sys.executable, "run_forecast.py", *overrides]

    n_jobs = _count_sweep_jobs(overrides)
    jobs_str = f"  ({n_jobs} jobs)" if n_jobs is not None else ""
    display = "python run_forecast.py " + " ".join(overrides)
    print(f"\nRunning: {display}{jobs_str}")
    print("-" * min(len(display) + len(jobs_str) + 9, 80))

    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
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


def main() -> None:
    args = parse_args()

    run_forecast(args.overrides)
    run_aggregator(find_latest_multirun_dir(), args.aggregator)


if __name__ == "__main__":
    main()
