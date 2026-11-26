"""
Score two simple forecast baselines against finished runs.

For each run folder, the observed series and the train/forecast split are read
from the run's saved *_results.npz, and two baselines are scored on the same
forecast window as the run's own model:

  persistence : the mean of the last PERSISTENCE_DAYS days of training data,
                held flat over the whole forecast window.
  linear      : a straight line fitted (least squares) to the last LINEAR_DAYS
                days of training data, extrapolated over the forecast window and
                clipped at zero (case counts cannot be negative).

Both windows are measured in days on the run's time axis (ts_raw), not in
number of observations, so a gappy series such as covid_de_wave1_mtw uses the
observations inside the last 7 / 14 days rather than the last 7 / 14 rows.

The baselines depend only on the data and the split, so every run on the same
dataset and split gets the same baseline numbers; only the model column differs.

Printed per run: the model's forecast MAE, each baseline's MAE, and the ratio
model MAE / baseline MAE (below 1 means the model beats that baseline).

Usage:
    uv run python scripts/forecast_baselines.py outputs/2026-11-26/basic_run_12-08-08
    uv run python scripts/forecast_baselines.py outputs/2026-11-26/*     # several runs
"""
import sys
from pathlib import Path

# This script lives in scripts/, so the project root (which exposes the `src` package)
# is not on sys.path when run as `python scripts/forecast_baselines.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.utils.load_run import load_hydra_run
from src.utils.post_run_analysis import scaler_performance


PERSISTENCE_DAYS = 7   # one week, so the weekday reporting pattern averages out
LINEAR_DAYS      = 14  # two weeks: long enough to see a trend, short enough to be local


def persistence_forecast(ts_train: np.ndarray,
                         y_train: np.ndarray,
                         ts_forecast: np.ndarray,
                         days: float = PERSISTENCE_DAYS,
                         ) -> np.ndarray:
    """
    Flat forecast: the mean of the training observations in the last `days` days.

    Returns:
        pred: (n_forecast,) the same value at every forecast time

    Args:
        ts_train: (n_train,) training times in days
        y_train: (n_train,) training observations in raw units
        ts_forecast: (n_forecast,) forecast times; only their number is used
        days: length of the averaging window, in days, ending at the last training time

    Example:
        ts_train = [0, 1, ..., 59], days = 7  -> mean of y at t = 53, ..., 59
    """
    recent = ts_train > ts_train[-1] - days
    level = float(np.mean(y_train[recent]))
    return np.full(len(ts_forecast), level)


def linear_forecast(ts_train: np.ndarray,
                    y_train: np.ndarray,
                    ts_forecast: np.ndarray,
                    days: float = LINEAR_DAYS,
                    ) -> np.ndarray:
    """
    Linear trend forecast: a least-squares line through the training observations
    in the last `days` days, evaluated at the forecast times and clipped at zero.

    Returns:
        pred: (n_forecast,) the extrapolated line, never below zero

    Args:
        ts_train: (n_train,) training times in days
        y_train: (n_train,) training observations in raw units
        ts_forecast: (n_forecast,) times at which to evaluate the line
        days: length of the fitting window, in days, ending at the last training time
    """
    recent = ts_train > ts_train[-1] - days
    slope, intercept = np.polyfit(ts_train[recent], y_train[recent], deg=1)
    return np.clip(slope * ts_forecast + intercept, 0.0, None)


def score_run(run_dir: Path) -> dict[str, float | str]:
    """
    Score the run's model and both baselines on the run's own forecast window.

    Returns:
        row: data and architecture names, the three forecast MAEs and the two MAE ratios

    Args:
        run_dir: a finished Hydra run folder containing *_results.npz
    """
    run = load_hydra_run(run_dir)
    res = run.results
    n_train = int(res["num_train"])
    n_fore  = int(res["num_forecast"])

    # y_raw and ts_raw are the observed points (training then forecast), raw units
    ts, y = np.asarray(res["ts_raw"]), np.asarray(res["y_raw"])
    ts_train, y_train = ts[:n_train], y[:n_train]
    ts_fore,  y_fore  = ts[n_train:n_train + n_fore], y[n_train:n_train + n_fore]

    pred_persist = persistence_forecast(ts_train, y_train, ts_fore)
    pred_linear  = linear_forecast(ts_train, y_train, ts_fore)

    model_mae   = float(res["forecast/mae"])
    persist_mae = scaler_performance(y_fore, pred_persist, prefix="persistence")["persistence/mae"]
    linear_mae  = scaler_performance(y_fore, pred_linear,  prefix="linear")["linear/mae"]

    return {
        "run": run_dir.name,
        "data": str(run.cfg.data.name),
        "architecture": str(run.cfg.architecture.name),
        "model_mae": model_mae,
        "persistence_mae": persist_mae,
        "linear_mae": linear_mae,
        "model/persistence": model_mae / persist_mae,
        "model/linear": model_mae / linear_mae,
    }


def main(run_dirs: list[str]) -> None:
    """
    Print one row per run folder; folders without a results file are skipped.
    """
    header = (f"{'run':<28} {'data':<24} {'architecture':<26} {'model MAE':>10} "
              f"{'persist MAE':>12} {'linear MAE':>11} {'/persist':>9} {'/linear':>8}")
    print(header)
    print("-" * len(header))
    for d in run_dirs:
        try:
            r = score_run(Path(d))
        except (FileNotFoundError, RuntimeError) as e:
            print(f"skipped {d}: {e}", file=sys.stderr)
            continue
        print(f"{r['run']:<28} {r['data']:<24} {r['architecture']:<26} {r['model_mae']:>10.1f} "
              f"{r['persistence_mae']:>12.1f} {r['linear_mae']:>11.1f} "
              f"{r['model/persistence']:>9.2f} {r['model/linear']:>8.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
