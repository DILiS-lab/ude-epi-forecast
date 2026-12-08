"""
Plotting script for aggregated data
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _require_array(
    arrays: dict[str, np.ndarray],
    key: str,) -> np.ndarray:
    """
    Just a test to make sure the array exists
    """
    if key not in arrays:
        available = list(arrays.keys())
        raise KeyError(
            f"Missing array key {key!r}. Available keys: {available}"
        )

    return np.asarray(arrays[key])



def _grid_times(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """
    Time axis of the grid arrays (compartments_raw, correction_traj, base_values_traj).

    Args:
        arrays - aggregated or per-run arrays

    Returns:
        ts - grid_ts_raw; ts_raw for runs saved before the solver grid existed, when
             these arrays were still on the observation days
    """
    if "grid_ts_raw" in arrays:
        return np.asarray(arrays["grid_ts_raw"])
    return _require_array(arrays, "ts_raw")


def plot_train_loss_ensemble(
        arrays: dict[str, np.ndarray],
        show: bool = True,
        save_path: Optional[str | Path]= None,
) -> None:
    """
    We want to plot the ensemble training curves

    should be (n_runs, n_epochs)
    original key was train/loss
    in aggregation we have train_loss
    """
    losses = _require_array(arrays, "train_loss")

    if losses.ndim == 1:
        losses = losses[None, :]

    fig, ax = plt.subplots(figsize = (7,4))

    for run_idx in range(losses.shape[0]):
        ax.plot(losses[run_idx], linewidth=1.0, alpha = 0.7)

    ax.set_title("Training loss across runs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")


    if np.all(losses > 0):
        ax.set_yscale("log")

    ax.grid(True)
    fig.tight_layout()


    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)



def plot_metric_hist(
    summary_df: pd.DataFrame,
    *,
    metric_col: str = "forecast_rel_rmse",
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Histogram of one scalar metric from sweep_summary.csv.
    """
    if metric_col not in summary_df.columns:
        raise KeyError(
            f"Missing column {metric_col!r}. "
            f"Available columns: {list(summary_df.columns)}"
        )

    values = summary_df[metric_col].dropna().to_numpy()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values)

    ax.set_title(f"Distribution of {metric_col}")
    ax.set_xlabel(metric_col)
    ax.set_ylabel("Count")
    ax.grid(True)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


_PALETTE = [
    "#2196F3", "#E91E63", "#FF9800",
    "#4CAF50", "#9C27B0", "#00BCD4",
]


def plot_trajectory_comparison(
    summary_df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    *,
    group_col: str = "model",
    metric_col: str = "forecast_rel_rmse",
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    title: str | None = None,
    y_label: str = "new cases",
    show: bool = True,
    save_path: Optional[str | Path] = None,
    y_max: float | None = None,
) -> None:
    """
    Observed vs predicted trajectories, grouped by group_col (e.g. 'model' or 'prior').

    Multiple runs per group (seeds) are drawn as thin semi-transparent lines;
    the median across seeds is drawn as a thicker line.

    y_max - cut the y-axis here (None = matplotlib fits every line); see
        plot_agg_trajectory_comparison_data_range
    """
    ts    = _require_array(arrays, "ts_raw")
    y_obs = _require_array(arrays, "y_raw")
    preds = _require_array(arrays, "preds_raw")    # (n_runs, T)

    if preds.ndim == 1:
        preds = preds[None, :]

    groups = summary_df[group_col].unique()
    color_map = colors or {g: _PALETTE[i % len(_PALETTE)] for i, g in enumerate(groups)}
    label_map = labels or {}

    split_t = None
    if "time_split_time" in summary_df.columns and summary_df["time_split_time"].notna().any():
        split_t = float(summary_df["time_split_time"].dropna().iloc[0])

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ts, y_obs, color="black", linewidth=2.5, label="Observed", zorder=5)

    for group in groups:
        mask        = summary_df[group_col] == group
        idxs        = summary_df[mask].index.tolist()
        color       = color_map.get(group, "grey")
        lbl         = label_map.get(group, str(group))
        group_preds = preds[idxs]                      # (n_seeds, T)
        median_pred = np.median(group_preds, axis=0)

        for pred in group_preds:
            ax.plot(ts, pred, color=color, linewidth=1.0, alpha=0.35, linestyle="--")

        med_metric = float(np.median(summary_df.loc[mask, metric_col].dropna()))
        ax.plot(ts, median_pred, color=color, linewidth=2.2, linestyle="--",
                label=f"{lbl}  ({metric_col.split('/')[-1]}={med_metric:.2f})")

    if split_t is not None:
        ax.axvline(split_t, color="black", linestyle=":", linewidth=1.8,
                   label="forecast start")
        ax.axvspan(ts[0], split_t, alpha=0.05, color="steelblue")
        ax.axvspan(split_t, ts[-1], alpha=0.05, color="orange")

    if y_max is not None:
        ax.set_ylim(min(0.0, float(np.nanmin(y_obs))), y_max)

    ax.set_xlabel("Day")
    ax.set_ylabel(y_label)
    ax.set_title(title or f"Observed vs predicted — grouped by {group_col}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_agg_trajectory_comparison_data_range(
    summary_df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    *,
    group_col: str = "model",
    data_factor: float = 1.5,
    y_label: str = "new cases",
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> int:
    """
    plot_trajectory_comparison with the y-axis fixed to the data: 0 up to data_factor x the
    largest observed value. A run that blows up (near-exponential, huge) leaves the top of the
    plot instead of squashing every other line flat; the title says how many runs go above it.
    Only the view changes, not the data.

    Returns:
        n_above - number of runs whose prediction goes above the plotted range

    Args:
        summary_df, arrays, group_col, y_label, show, save_path - as plot_trajectory_comparison
        data_factor - top of the y-axis as a multiple of the largest observed value
    """
    y_obs = _require_array(arrays, "y_raw")
    preds = _require_array(arrays, "preds_raw")
    if preds.ndim == 1:
        preds = preds[None, :]

    y_max = data_factor * float(np.nanmax(y_obs))
    # a run counts as above the plot if any of its predictions is above y_max or not finite
    n_above = int(np.sum(np.any(~np.isfinite(preds) | (preds > y_max), axis=1)))

    title = f"Observed vs predicted — grouped by {group_col} (y-axis up to {data_factor:g}x the data)"
    if n_above:
        title += f" — {n_above} of {len(preds)} runs go above the plot"

    plot_trajectory_comparison(summary_df, arrays, group_col=group_col, title=title,
                               y_label=y_label, show=show, save_path=save_path, y_max=y_max)
    return n_above


def plot_training_curve_comparison(
    summary_df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    *,
    group_col: str = "model",
    title: str | None = None,
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Training loss against epoch, grouped by group_col (e.g. 'prior' or 'seed'): each run a thin
    line, the median of each group a thick line, one colour per group. Log scale when every
    loss is positive. Runs that stopped early are NaN-padded by stack_arrays, so their line
    ends at their last epoch.

    Returns:
        None - draws (and saves when save_path is given)

    Args:
        summary_df - sweep_summary.csv, rows in the same order as the stacked arrays
        arrays - arrays.npz (uses train_loss, shape (n_runs, n_epochs))
        group_col - sweep_summary.csv column to colour the runs by
        title - plot title; None = "Training loss — grouped by <group_col>"
        show - plt.show() at the end; False closes the figure
        save_path - where to save the figure; None = don't save
    """
    losses = _require_array(arrays, "train_loss")
    if losses.ndim == 1:
        losses = losses[None, :]
    epochs = np.arange(1, losses.shape[1] + 1)

    groups = summary_df[group_col].unique()
    color_map = {g: _PALETTE[i % len(_PALETTE)] for i, g in enumerate(groups)}

    fig, ax = plt.subplots(figsize=(12, 4))
    for group in groups:
        idxs = summary_df[summary_df[group_col] == group].index.tolist()
        color = color_map[group]
        for loss in losses[idxs]:
            ax.plot(epochs, loss, color=color, linewidth=1.0, alpha=0.35)
        # nanmedian: runs that stopped early are NaN-padded (stack_arrays), the median is
        # over the runs still training at that epoch
        ax.plot(epochs, np.nanmedian(losses[idxs], axis=0), color=color, linewidth=2.2,
                label=str(group))

    trained = losses[~np.isnan(losses)]
    if np.all(np.isfinite(trained)) and np.all(trained > 0):
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("training loss")
    ax.set_title(title or f"Training loss — grouped by {group_col}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# swept key (as Hydra names it) -> a short sweep_summary.csv column name, for the comparison
# plots. A swept key not listed here uses its own column (named by the key itself).
SWEEP_KEY_TO_COLUMN = {
    "priors": "prior",
    "architecture": "model",
    "data": "data",
    "training": "training",
    "nn": "nn",
    "experiments.seed": "seed",
    "ode_init.row": "ode_init_row",
    "data.modelling_space.y_scaler": "y_scaler",
    "training.optimizer.learning_rate.init_value": "lr",
}


def plot_comparisons_by_sweep(result, swept_keys: list[str]) -> list[Path]:
    """
    For each swept key, plots comparing its values, runs coloured by value, into
    <aggregate>/plots/:
        trajectory_comparison_<axis>.png             observed vs predicted
        trajectory_comparison_data_range_<axis>.png  the same, y-axis fixed to the data
                                                      (a blown-up run can't squash the rest)
        training_curve_comparison_<axis>.png         training loss against epoch
    where <axis> is the swept axis's summary column, e.g. prior, seed. A multistart
    (ode_init.row swept) also gets multistart_parcoords.html (plot_multistart_parcoords).
    Made automatically at the end of a multirun. Trajectories are skipped when the runs'
    predictions have different lengths (preds_raw not stacked, e.g. rolling origin; those get
    one set per cut-off from plot_by_train_end in hydra_aggregator.py).

    Returns:
        saved - the plot files written ([] if none)

    Args:
        result - the AggregateResult (uses result.summary, result.arrays, result.out_dir)
        swept_keys - what the multirun sweeps, e.g. ["priors", "experiments.seed"] (sweep_values)
    """
    plots_dir = result.out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for key in swept_keys:
        # a short name if the table has one; otherwise the key itself, which is a column too
        # (extract_scalar_row adds one per override)
        column = SWEEP_KEY_TO_COLUMN.get(key, key)
        if column is None or column not in result.summary.columns:
            continue
        if "preds_raw" in result.arrays:
            path = plots_dir / f"trajectory_comparison_{column}.png"
            plot_trajectory_comparison(result.summary, result.arrays, group_col=column,
                                       y_label="observed", show=False, save_path=path)
            range_path = plots_dir / f"trajectory_comparison_data_range_{column}.png"
            plot_agg_trajectory_comparison_data_range(result.summary, result.arrays,
                                                      group_col=column, y_label="observed",
                                                      show=False, save_path=range_path)
            saved += [path, range_path]
        if "train_loss" in result.arrays:
            path = plots_dir / f"training_curve_comparison_{column}.png"
            plot_training_curve_comparison(result.summary, result.arrays, group_col=column,
                                           show=False, save_path=path)
            saved.append(path)

    # a multistart (ode_init.row swept): every start's values against its forecast error
    if "ode_init.row" in swept_keys:
        path = plot_multistart_parcoords(result.summary, result.out_dir.parent,
                                         save_path=plots_dir / "multistart_parcoords.html")
        if path is not None:
            saved.append(path)
    return saved


def plot_multistart_parcoords(summary_df: pd.DataFrame,
                              sweep_dir: str | Path,
                              *,
                              color_col: str = "forecast_rel_rmse",
                              color_max: float = 2.0,
                              save_path: str | Path | None = None,
                              show: bool = False) -> Path | None:
    """
    Parallel coordinates of a multistart: one line per start, crossing its drawn starting values
    (the columns of the table of starts that vary) and ending at its forecast error, coloured by
    that error. Interactive (plotly): dragging along an axis keeps only the starts in that range,
    e.g. select low errors to see where the good starts came from (the basin; the starts, not the
    trained values). Log-distributed entries and the error are on log10 axes.

    Returns:
        save_path - the html written; None if the sweep folder has no table of starts

    Args:
        summary_df - sweep_summary.csv (needs ode_init_row and color_col), one row per completed run
        sweep_dir  - the multirun folder holding ode_init_<prior>.csv / .json
        color_col  - summary column for the last axis and the colour
        color_max  - top of the colour scale (blow-ups don't squash it; the axis keeps their value)
        save_path  - where to write the html; None = don't save
        show       - open it in the browser
    """
    import plotly.graph_objects as go   # pylint: disable=import-outside-toplevel

    sweep_dir = Path(sweep_dir)
    tables = sorted(sweep_dir.glob("ode_init_*.csv"))
    if not tables:
        return None
    table = pd.read_csv(tables[0], index_col="row")
    with open(tables[0].with_suffix(".json"), encoding="utf-8") as f:
        parameters = json.load(f)["parameters"]

    # only the columns that vary (drawn); fixed ones are the same line for every start
    drawn = [c for c in table.columns if parameters[c]["start"] != "fixed_initial_value"]
    runs = summary_df.set_index("ode_init_row")[[color_col]]
    starts = table[drawn].join(runs, how="inner")       # completed runs only

    dimensions = []
    for col in drawn:
        dist_type = (parameters[col]["start_dist"] or {}).get("dist_type", "")
        log = dist_type.startswith("log")
        values = np.log10(starts[col]) if log else starts[col]
        dimensions.append(dict(label=f"log10 {col}" if log else col, values=values))
    error = np.log10(starts[color_col])
    dimensions.append(dict(label=f"log10 {color_col}", values=error))

    fig = go.Figure(go.Parcoords(
        line=dict(color=error.clip(upper=np.log10(color_max)), colorscale="Viridis_r",
                  showscale=True, colorbar=dict(title=f"log10 {color_col}")),
        dimensions=dimensions,
    ))
    fig.update_layout(title=f"Multistart: {len(starts)} starts vs {color_col} "
                            f"(drag on an axis to select)")

    if save_path is not None:
        save_path = Path(save_path)
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return save_path


def plot_metric_by_group(
    summary_df: pd.DataFrame,
    *,
    group_col: str = "model",
    metric_col: str = "forecast_rel_rmse",
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    title: str | None = None,
    sort_by_median: bool = True,
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Bar (median) + scatter (individual seeds) of metric_col grouped by group_col.
    Useful for comparing priors or model variants across seeds.
    """
    groups = summary_df[group_col].dropna().unique().tolist()
    color_map = colors or {g: _PALETTE[i % len(_PALETTE)] for i, g in enumerate(groups)}
    label_map = labels or {}

    medians = {
        g: float(np.median(summary_df[summary_df[group_col] == g][metric_col].dropna()))
        for g in groups
    }
    if sort_by_median:
        groups = sorted(groups, key=lambda g: medians[g])

    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 1.4), 4))

    for i, group in enumerate(groups):
        vals  = summary_df[summary_df[group_col] == group][metric_col].dropna().tolist()
        color = color_map.get(group, "grey")
        lbl   = label_map.get(group, str(group))

        ax.bar(i, medians[group], color=color, alpha=0.6, width=0.5, label=lbl)
        ax.scatter([i] * len(vals), vals, color=color, s=40,
                   zorder=4, edgecolors="white", linewidths=0.5)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(
        [label_map.get(g, str(g)) for g in groups],
        rotation=30, ha="right"
    )
    ax.set_ylabel(metric_col)
    ax.set_title(title or f"{metric_col} by {group_col}  (bar=median, dots=seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_trajectory_grid(
    summary_df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    *,
    row_col: str = "strategy",
    color_col: str = "loss",
    metric_col: str = "forecast_rel_rmse",
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    title: str | None = None,
    y_label: str = "new cases",
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Grid of trajectory plots: one subplot per unique value of row_col,
    trajectories colored by color_col. Thin lines = individual seeds,
    thick dashed = median across seeds.
    """
    ts    = _require_array(arrays, "ts_raw")
    y_obs = _require_array(arrays, "y_raw")
    preds = _require_array(arrays, "preds_raw")
    if preds.ndim == 1:
        preds = preds[None, :]

    row_vals   = summary_df[row_col].dropna().unique().tolist()
    color_vals = summary_df[color_col].dropna().unique().tolist()
    color_map  = colors or {c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(color_vals)}
    label_map  = labels or {}

    split_t = None
    if "time_split_time" in summary_df.columns and summary_df["time_split_time"].notna().any():
        split_t = float(summary_df["time_split_time"].dropna().iloc[0])

    n = len(row_vals)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, row_val in zip(axes, row_vals):
        ax.plot(ts, y_obs, color="black", linewidth=2.0, label="Observed", zorder=5)

        for color_val in color_vals:
            mask  = (summary_df[row_col] == row_val) & (summary_df[color_col] == color_val)
            idxs  = summary_df[mask].index.tolist()
            if not idxs:
                continue
            color = color_map.get(color_val, "grey")
            lbl   = label_map.get(color_val, str(color_val))

            group_preds = preds[idxs]
            median_pred = np.median(group_preds, axis=0)
            med_metric  = float(np.median(summary_df.loc[mask, metric_col].dropna()))

            for pred in group_preds:
                ax.plot(ts, pred, color=color, linewidth=0.8, alpha=0.35, linestyle="--")
            ax.plot(ts, median_pred, color=color, linewidth=2.0, linestyle="--",
                    label=f"{lbl} ({med_metric:.2f})")

        if split_t is not None:
            ax.axvline(split_t, color="black", linestyle=":", linewidth=1.5)
            ax.axvspan(ts[0], split_t, alpha=0.05, color="steelblue")
            ax.axvspan(split_t, ts[-1], alpha=0.05, color="orange")

        ax.set_title(label_map.get(row_val, str(row_val)))
        ax.set_xlabel("Day")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel(y_label)
    fig.suptitle(title or f"Trajectories by {color_col}  |  one panel per {row_col}", y=1.02)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_metric_scatter(
    summary_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str = "forecast_rel_rmse",
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Scatter plot of a hyperparameter/config column against a metric.

    Example:
        x_col = "width_size"
        y_col = "forecast_rel_rmse"
    """
    for col in (x_col, y_col):
        if col not in summary_df.columns:
            raise KeyError(
                f"Missing column {col!r}. "
                f"Available columns: {list(summary_df.columns)}"
            )

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.scatter(summary_df[x_col], summary_df[y_col])

    ax.set_title(f"{y_col} vs {x_col}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(True)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_latent_states_ensemble(
    arrays: dict[str, np.ndarray],
    *,
    state_names: list[str] | None = None,
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Fan plot of renormalised compartment trajectories across seeds.
    compartments_raw: (n_runs, T, D).
    Renormalisation is per-run per-compartment (matches plot_compartments_renorm).
    """
    comps = _require_array(arrays, "compartments_raw")
    ts    = _grid_times(arrays)

    if comps.ndim == 2:
        comps = comps[None]
    n_runs, _, D = comps.shape

    if state_names is None:
        state_names = [f"z{i}" for i in range(D)]

    max_vals   = np.abs(comps).max(axis=1, keepdims=True) + 1e-10
    comps_norm = comps / max_vals

    fig, axes = plt.subplots(1, D, figsize=(4 * D, 4), sharey=True)
    if D == 1:
        axes = [axes]

    for i, (ax, name) in enumerate(zip(axes, state_names)):
        color = _PALETTE[i % len(_PALETTE)]
        for r in range(n_runs):
            ax.plot(ts, comps_norm[r, :, i], color=color, alpha=0.35, linewidth=0.9)
        median = np.median(comps_norm[:, :, i], axis=0)
        ax.plot(ts, median, color=color, linewidth=2.2, label="median")
        ax.set_title(name)
        ax.set_xlabel("Time")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Re-normalised state")
    fig.suptitle(f"Latent state ensemble  (n={n_runs})")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_correction_ensemble(
    arrays: dict[str, np.ndarray],
    *,
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Fan plot of the applied correction (corrected - base) across seeds.
    correction_traj: (n_runs, T, n_active).
    correction_active_idx: (n_active,) — which flow each column corresponds to.
    """
    corr = _require_array(arrays, "correction_traj")
    ts   = _grid_times(arrays)

    if corr.ndim == 2:
        corr = corr[None]
    n_runs, _, n_active = corr.shape

    active_idx = None
    if "correction_active_idx" in arrays:
        active_idx = np.asarray(arrays["correction_active_idx"]).ravel()

    fig, axes = plt.subplots(1, n_active, figsize=(4 * n_active, 4), sharey=False)
    if n_active == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        flow_label = f"flow {int(active_idx[k])}" if active_idx is not None else f"correction {k}"
        color = _PALETTE[k % len(_PALETTE)]
        for r in range(n_runs):
            ax.plot(ts, corr[r, :, k], color=color, alpha=0.35, linewidth=0.9)
        median = np.median(corr[:, :, k], axis=0)
        ax.plot(ts, median, color=color, linewidth=2.2, label="median")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(f"correction: {flow_label}")
        ax.set_xlabel("Time")
        ax.set_ylabel("Correction")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Correction ensemble  (n={n_runs})")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_correction_vs_base(
    arrays: dict[str, np.ndarray],
    *,
    show: bool = True,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Plots the applied correction (corrected - base) against the raw/uncorrected
    base value it's correcting, one subplot per active index, on twin y-axes
    (base value and correction are generally different scales).
    correction_traj / base_values_traj: (n_runs, T, n_active).
    correction_labels: (n_active,) — human-readable name per column (e.g. "beta").
    """
    corr = _require_array(arrays, "correction_traj")
    base = _require_array(arrays, "base_values_traj")
    ts   = _grid_times(arrays)

    if corr.ndim == 2:
        corr = corr[None]
    if base.ndim == 2:
        base = base[None]
    n_runs, _, n_active = corr.shape

    labels = None
    if "correction_labels" in arrays:
        labels = np.asarray(arrays["correction_labels"]).ravel()

    fig, axes = plt.subplots(1, n_active, figsize=(4 * n_active, 4), sharey=False)
    if n_active == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        label = str(labels[k]) if labels is not None else f"correction {k}"
        color_base = _PALETTE[k % len(_PALETTE)]
        color_corr = _PALETTE[(k + 1) % len(_PALETTE)]

        for r in range(n_runs):
            ax.plot(ts, base[r, :, k], color=color_base, alpha=0.25, linewidth=0.8)
        ax.plot(ts, np.median(base[:, :, k], axis=0), color=color_base, linewidth=2.2,
                label="base (median)")
        ax.set_ylabel("Base value", color=color_base)
        ax.tick_params(axis="y", labelcolor=color_base)

        ax_corr = ax.twinx()
        for r in range(n_runs):
            ax_corr.plot(ts, corr[r, :, k], color=color_corr, alpha=0.25,
                         linewidth=0.8, linestyle="--")
        ax_corr.plot(ts, np.median(corr[:, :, k], axis=0), color=color_corr, linewidth=2.2,
                     linestyle="--", label="correction (median)")
        ax_corr.axhline(0.0, color="black", linestyle=":", linewidth=0.8)
        ax_corr.set_ylabel("Correction (corrected - base)", color=color_corr)
        ax_corr.tick_params(axis="y", labelcolor=color_corr)

        ax.set_title(label)
        ax.set_xlabel("Time")
        ax.grid(alpha=0.3)

    fig.suptitle(f"Correction vs. base value  (n={n_runs})")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)










def plot_parcoords_scan(
    summary_df: pd.DataFrame,
    *,
    dims: list[str] = ["width_size", "depth", "seed"],
    color_col: str = "forecast_rel_rmse",
    colorscale: str = "Viridis",
    title: str | None = None,
    show: bool = True,
    save_path: Optional[str | Path] = None,
):
    """
    Parallel-coordinates plot for hyperparameter scans, e.g.
    width_size / depth / seed vs forecast_rel_rmse.

    Requires plotly (notebook/conda env, not a hard project dependency).
    save_path with a ".html" suffix writes an interactive figure;
    any other suffix is exported as a static image via kaleido.
    """
    import plotly.graph_objects as go

    for col in (*dims, color_col):
        if col not in summary_df.columns:
            raise KeyError(
                f"Missing column {col!r}. "
                f"Available columns: {list(summary_df.columns)}"
            )

    fig = go.Figure(data=go.Parcoords(
        line=dict(
            color=summary_df[color_col],
            colorscale=colorscale,
            showscale=True,
            colorbar=dict(title=color_col),
        ),
        dimensions=[dict(label=d, values=summary_df[d]) for d in dims],
    ))
    fig.update_layout(title=title or f"{', '.join(dims)} vs {color_col}")

    if save_path is not None:
        save_path = Path(save_path)
        if save_path.suffix == ".html":
            fig.write_html(str(save_path))
        else:
            fig.write_image(str(save_path))

    if show:
        fig.show()

    return fig


def plot_rolling_origin_trajectories(
    multirun_dir: str | Path,
    *,
    show: bool = True,
    save_path: Optional[str | Path] = None,
    title: str | None = None,
    figsize: tuple[float, float] = (12, 5),
) -> plt.Figure:
    """
    Plot all rolling-origin prediction trajectories from a local Hydra multirun.

    For each run:
      - full prediction trajectory (train + forecast window) coloured by train_end
      - vertical dashed line at the forecast origin (train_end)
      - shaded band over the forecast window

    Observed data is shown once as a solid black line.
    Colourmap runs light→dark with increasing train_end.
    """
    from src.utils.hydra_aggregator import scan_multirun_subdirs, load_one_run

    multirun_dir = Path(multirun_dir).expanduser().resolve()
    run_dirs = scan_multirun_subdirs(multirun_dir)

    # --- collect runs --------------------------------------------------
    runs: list[dict] = []
    for run_dir in run_dirs:
        try:
            cfg, arrays, _, _choices = load_one_run(run_dir)
        except FileNotFoundError:
            continue
        if "ts_raw" not in arrays or "preds_raw" not in arrays:
            continue
        runs.append({
            "ts":       np.asarray(arrays["ts_raw"]),
            "preds":    np.asarray(arrays["preds_raw"]),
            "y_obs":    np.asarray(arrays["y_raw"]),
            "origin":   float(arrays.get("time/split_time", arrays.get("num_train", 0))),
            "fc_end":   float(arrays.get("time/forecast_end", arrays["ts_raw"][-1])),
        })

    if not runs:
        raise RuntimeError(f"No successful runs found in {multirun_dir}")

    runs.sort(key=lambda r: r["origin"])
    origins = np.array([r["origin"] for r in runs])
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(vmin=origins.min(), vmax=origins.max())

    # --- plot ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    # observed data — use the longest run's y_obs (all runs share the same series)
    longest = max(runs, key=lambda r: len(r["y_obs"]))
    ax.plot(longest["ts"], longest["y_obs"],
            color="black", lw=1.8, label="Observed", zorder=5)

    for r in runs:
        colour = cmap(norm(r["origin"]))
        ts, preds = r["ts"], r["preds"]
        origin, fc_end = r["origin"], r["fc_end"]

        train_mask    = ts <= origin
        forecast_mask = (ts > origin) & (ts <= fc_end)

        # training fit — faint
        ax.plot(ts[train_mask], preds[train_mask],
                color=colour, lw=1.0, alpha=0.35)
        # forecast — full colour, thicker
        ax.plot(ts[forecast_mask], preds[forecast_mask],
                color=colour, lw=2.0, alpha=0.85)

        # forecast origin line
        ax.axvline(origin, color=colour, lw=0.7, linestyle="--", alpha=0.5)

        # shaded forecast band
        if forecast_mask.any():
            ax.axvspan(origin, fc_end, color=colour, alpha=0.05)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Forecast origin (train_end)")

    ax.set_xlabel("Time index")
    ax.set_ylabel("New cases")
    ax.set_title(title or "Rolling origin trajectories")
    ax.legend(loc="upper left")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    else:
        plt.close(fig)

    return fig














def plot_rolling_origin_trajectories_uq(
    multirun_dir: str | Path,
    *,
    n_std: float = 2.0,
    show: bool = True,
    save_path: Optional[str | Path] = None,
    title: str | None = None,
    figsize: tuple[float, float] = (12, 5),
) -> plt.Figure:
    """
    NOTE: WIP

    Like plot_rolling_origin_trajectories, plus a shaded +/- n_std predictive
    band over each run's forecast window, read from preds_std_raw.

    preds_std_raw is only saved when the model's prediction map is
    heteroscedastic (e.g. HeteroscedasticFlow) -- build_run_analysis only
    populates it when model.prediction() returns (mean, log_var). Runs
    without it are skipped with a printed note, not silently dropped.

    The band is drawn only over the forecast window (not the full train+
    forecast span): with 7 overlapping origins, full-length bands would be
    unreadable clutter, whereas forecast windows are short and origins are
    spaced further apart than one horizon, so the bands stay mostly distinct.
    """
    from src.utils.hydra_aggregator import scan_multirun_subdirs, load_one_run

    multirun_dir = Path(multirun_dir).expanduser().resolve()
    run_dirs = scan_multirun_subdirs(multirun_dir)

    # --- collect runs --------------------------------------------------
    runs: list[dict] = []
    for run_dir in run_dirs:
        try:
            cfg, arrays, _, _choices = load_one_run(run_dir)
        except FileNotFoundError:
            continue
        if "ts_raw" not in arrays or "preds_raw" not in arrays:
            continue
        if "preds_std_raw" not in arrays:
            print(f"skipping {run_dir.name} — no preds_std_raw (not a heteroscedastic run)")
            continue
        runs.append({
            "ts":       np.asarray(arrays["ts_raw"]),
            "preds":    np.asarray(arrays["preds_raw"]),
            "std":      np.asarray(arrays["preds_std_raw"]),
            "y_obs":    np.asarray(arrays["y_raw"]),
            "origin":   float(arrays.get("time/split_time", arrays.get("num_train", 0))),
            "fc_end":   float(arrays.get("time/forecast_end", arrays["ts_raw"][-1])),
        })

    if not runs:
        raise RuntimeError(
            f"No runs with preds_std_raw found in {multirun_dir} "
            "(need a heteroscedastic prediction map, e.g. architecture=ude_uq)"
        )

    runs.sort(key=lambda r: r["origin"])
    origins = np.array([r["origin"] for r in runs])
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(vmin=origins.min(), vmax=origins.max())

    # --- plot ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    longest = max(runs, key=lambda r: len(r["y_obs"]))
    ax.plot(longest["ts"], longest["y_obs"],
            color="black", lw=1.8, label="Observed", zorder=5)

    for r in runs:
        colour = cmap(norm(r["origin"]))
        ts, preds, std = r["ts"], r["preds"], r["std"]
        origin, fc_end = r["origin"], r["fc_end"]

        train_mask    = ts <= origin
        forecast_mask = (ts > origin) & (ts <= fc_end)

        ax.plot(ts[train_mask], preds[train_mask],
                color=colour, lw=1.0, alpha=0.35)
        ax.plot(ts[forecast_mask], preds[forecast_mask],
                color=colour, lw=2.0, alpha=0.85)
        ax.axvline(origin, color=colour, lw=0.7, linestyle="--", alpha=0.5)

        if forecast_mask.any():
            ax.axvspan(origin, fc_end, color=colour, alpha=0.05)
            ax.fill_between(
                ts[forecast_mask],
                preds[forecast_mask] - n_std * std[forecast_mask],
                preds[forecast_mask] + n_std * std[forecast_mask],
                color=colour, alpha=0.15, linewidth=0,
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Forecast origin (train_end)")

    ax.set_xlabel("Time index", fontsize=9)
    ax.set_title(title or f"Rolling origin trajectories (±{n_std:g}σ predictive band)")
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    else:
        plt.close(fig)

    return fig


def plot_correction_vs_base_by_origin(
    multirun_dir: str | Path,
    *,
    show: bool = True,
    save_path: Optional[str | Path] = None,
    title: str | None = None,
    figsize: tuple[float, float] = (12, 6),
) -> plt.Figure:
    """
    Overlay correction_traj / base_values_traj across all rolling-origin runs in a
    local Hydra multirun, one line per origin, colour-coded by train_end -- same
    convention as plot_rolling_origin_trajectories.

    Reads each run's own correction_traj/base_values_traj directly from its raw
    results file (not the aggregate): their length scales with train_end, so they
    can't be np.stack()'d across origins -- aggregate_multirun() silently drops
    them when that happens ("shapes do not match"). Looping per-run and plotting
    each on its own ts slice sidesteps that, same as plot_rolling_origin_trajectories
    already does for preds_raw.

    Two stacked panels sharing the time axis (base on top, correction below).
    Only the first active correction index is plotted -- this whole framework
    restricts to one active correction at a time, so that's always the one that
    matters.
    """
    from src.utils.hydra_aggregator import scan_multirun_subdirs, load_one_run

    multirun_dir = Path(multirun_dir).expanduser().resolve()
    run_dirs = scan_multirun_subdirs(multirun_dir)

    runs: list[dict] = []
    label = None
    for run_dir in run_dirs:
        try:
            _cfg, arrays, _, _choices = load_one_run(run_dir)
        except FileNotFoundError:
            continue
        if not {"ts_raw", "correction_traj", "base_values_traj"} <= arrays.keys():
            continue
        if label is None and "correction_labels" in arrays:
            label = str(np.asarray(arrays["correction_labels"]).ravel()[0])
        runs.append({
            "ts":     _grid_times(arrays),
            "corr":   np.asarray(arrays["correction_traj"])[:, 0],
            "base":   np.asarray(arrays["base_values_traj"])[:, 0],
            "origin": float(arrays.get("time/split_time", arrays.get("num_train", 0))),
        })

    if not runs:
        raise RuntimeError(
            f"No runs with correction_traj/base_values_traj found in {multirun_dir}"
        )

    runs.sort(key=lambda r: r["origin"])
    origins = np.array([r["origin"] for r in runs])
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(vmin=origins.min(), vmax=origins.max())

    fig, (ax_base, ax_corr) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    for r in runs:
        colour = cmap(norm(r["origin"]))
        ax_base.plot(r["ts"], r["base"], color=colour, lw=1.6, alpha=0.85)
        ax_corr.plot(r["ts"], r["corr"], color=colour, lw=1.6, alpha=0.85)
        ax_base.axvline(r["origin"], color=colour, lw=0.6, linestyle="--", alpha=0.4)
        ax_corr.axvline(r["origin"], color=colour, lw=0.6, linestyle="--", alpha=0.4)

    ax_corr.axhline(0.0, color="black", linestyle=":", linewidth=0.8)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=[ax_base, ax_corr], label="Forecast origin (train_end)")

    ax_base.set_ylabel(f"Base value{f' ({label})' if label else ''}")
    ax_corr.set_ylabel("Correction (corrected - base)")
    ax_corr.set_xlabel("Time index")
    ax_base.set_title(title or "Correction vs. base value across rolling origins")
    ax_base.grid(alpha=0.3)
    ax_corr.grid(alpha=0.3)

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    else:
        plt.close(fig)

    return fig
