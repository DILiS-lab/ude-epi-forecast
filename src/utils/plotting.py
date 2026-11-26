"""
Plotting script
"""
import json
from pathlib import Path
from typing import Any
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from omegaconf import DictConfig
import equinox as eqx
from src.models.base_ode import BaseODE
from src.data.data_structures import ExpData

plt.rcParams["axes.xmargin"] = 0.02
plt.rcParams["axes.ymargin"] = 0
# pylint: disable=trailing-whitespace

def plot_master_panel(*,
                    cfg: DictConfig,
                    exp_data: ExpData,
                    model: BaseODE,
                    history: dict[str, Any],
                    analysis: dict[str, Any],
                    plots_dir: Path,
                    show: bool = True,)-> None:
    """
    One master panel with fit, loss, latent dynamics, residuals,
    and vector-field diagnostics.
    """
    model_name = str(cfg.architecture.name).lower().replace(" ", "_")
    master_path = plots_dir / f"master_panel_{model_name}.png"
    # metadata
    data = str(cfg.data.name)
    model_name   = str(cfg.architecture.name).lower()
    model_family = str(cfg.architecture.family).lower()
    run_time = datetime.now().strftime("%d-%m-%Y")

    fig = plt.figure(figsize=(11, 9))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.35, 1, 1])

    ax_fit   = fig.add_subplot(gs[0, :])   # spans whole top row
    ax_loss  = fig.add_subplot(gs[1, 0])
    ax_three = fig.add_subplot(gs[1, 1])
    ax_four  = fig.add_subplot(gs[2, 0])
    ax_five  = fig.add_subplot(gs[2, 1])



    #----------------------------------------#
    # 1) Observed vs preds
    #----------------------------------------#

    plot_observed_predicted(ax_fit,
                            cfg,
                            model,
                            analysis)
    _save_panel(plots_dir, "fit.png", plot_observed_predicted, cfg, model, analysis)



    #----------------------------------------#
    # 2) Training
    #----------------------------------------#

    plot_training_loss(ax_loss,
                       cfg,
                       history)
    _save_panel(plots_dir, "loss.png", plot_training_loss, cfg, history)


    #----------------------------------------#
    # 3) State trajectories
    #----------------------------------------#
    if model_name == "mlp":
        plot_dataset_subsets(ax_three, cfg, exp_data)
    else:
        #plot_compartments_normalised(ax_state, cfg,model,analysis)
        #plot_compartments(ax_state, cfg, model, analysis)
        plot_compartments_renorm(ax_three, cfg, model, analysis)
        _save_panel(plots_dir, "three.png", plot_compartments_renorm, cfg, model, analysis)



    #----------------------------------------#
    # 4)
    #----------------------------------------#

    if model_family in ("mlp","node"):
        plot_residual(ax_four, analysis)
    else:
        perturbative = getattr(model, "interaction_type", None) == "perturbative"
        plot_correction_components(ax_four, analysis, column=0, perturbative=perturbative)
        _save_panel(plots_dir, "four.png", plot_correction_components, analysis,
                    column=0, perturbative=perturbative)



    #----------------------------------------#
    # 5) residual (test fit for the MLP)
    #----------------------------------------#

    if model_name == "mlp":
        plot_test_fit(
            ax_five,
            cfg,
            model,
            analysis,
        )
    else:
        plot_residual(ax_five, analysis)
        _save_panel(plots_dir, "five.png", plot_residual, analysis)



    #----------------------------------------#
    # Master panel title
    #----------------------------------------#
    title = f"[{model_name}] on [{data}] run on [{run_time}]"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    # saving
    if  plots_dir is not None:
        fig.savefig(str(master_path), dpi=200, bbox_inches="tight")

    # display while running
    if show:
        plt.show()
    else:
        plt.close(fig)













def make_time_label(time_col) -> str:
    """
    Axis label for the index-based time axis: an explicit integer time column
    gets "Time"; the row-index fallback gets "Time index".
    """
    return "Time index" if time_col in (None, "", "null") else "Time"


def plot_dataset_subsets(ax,
                         cfg: DictConfig,
                         exp_data: ExpData,
                         )->None:
    """
    Plot the entire raw dataset with shaded regions for training and forecast windows.
    """
    y_all  = np.asarray(exp_data.raw.y_raw)
    ts_all = np.asarray(exp_data.raw.ts_raw)
    train_mask = np.asarray(exp_data.split_meta.train_mask)
    forecast_mask = np.asarray(exp_data.split_meta.forecast_mask)
    time_label = make_time_label(getattr(cfg.data.time, "time_col", None))
    ylabel = str(cfg.data.col)

    ax.plot(ts_all, y_all, color="black", linewidth=1.5, label="full dataset")

    # shade training region
    if train_mask.any():
        ts_train = ts_all[train_mask]
        ax.axvspan(ts_train[0], ts_train[-1],
                   alpha=0.20, color="tab:blue", label="training")

    # shade forecast region
    if forecast_mask.any():
        ts_fore = ts_all[forecast_mask]
        fore_start = ts_train[-1] if train_mask.any() else ts_fore[0]
        ax.axvspan(fore_start, ts_fore[-1],
                   alpha=0.20, color="tab:orange", label="forecast")

    ax.set_title("Dataset with training & forecast regions")
    ax.set_xlabel(time_label)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend(loc="upper left")


def plot_compartments( ax,
                        cfg: DictConfig,
                        model: Any,
                        analysis: dict[str, Any],
                        )->None:
    """
    Plot of the latent states
    """
    mod_name = str(cfg.architecture.name).lower().replace(" ", "_")
    ts = analysis["grid_ts_raw"]     # compartments are on the solver grid
    zs = np.asarray(analysis["sol"].ys)
    time_label = make_time_label(getattr(cfg.data.time, "time_col", None))

    if zs.ndim == 1:
        zs = zs[:, None]

    if  hasattr(model, "prior"):
        labels = model.prior.state_names
    else:
        labels = [f"z{i}" for i in range(zs.shape[1])]

    if len(labels) != zs.shape[1]:
        labels = [f"z{i}" for i in range(zs.shape[1])]

    for i, label in enumerate(labels):
        ax.plot(ts, zs[:, i], label=label)

    ax.set_title(f"Latent state trajectories of {mod_name}")
    ax.set_xlabel(time_label)
    ax.set_ylabel("State")
    ax.grid(True)
    ax.legend()


def plot_compartments_normalised(
                        ax,
                        cfg: DictConfig,
                        model : Any,
                        analysis: dict[str, Any])-> None:
    """
    Plot of the latent states scaled by the max
    """
    model_name = str(cfg.architecture.name).lower().replace(" ", "_")
    ts = analysis["grid_ts_raw"]     # compartments are on the solver grid
    zs = np.asarray(analysis["sol"].ys)
    time_label = make_time_label(getattr(cfg.data.time, "time_col", None))

    if zs.ndim == 1:
        zs = zs[:, None]

    if  hasattr(model, "prior"):
        labels = model.prior.state_names
    else:
        labels = [f"z{i}" for i in range(zs.shape[1])]

    if len(labels) != zs.shape[1]:
        labels = [f"z{i}" for i in range(zs.shape[1])]


    for i, label in enumerate(labels):
        max_scale = np.max(np.abs(zs[:, i]))
        if max_scale > 1e-12:
            zi_scaled =  zs[:, i] / max_scale
        else:
            zi_scaled =  zs[:, i]
        ax.plot(ts, zi_scaled, label=label)

    ax.set_title(
        f"Renormalised states of {model_name} by max[z]")
    ax.set_xlabel(time_label)
    ax.set_ylabel("(renormalised) State")
    ax.grid(True)
    ax.legend()





def plot_observed_predicted(ax_fit,
                            cfg: DictConfig,
                            model: eqx.Module,
                            analysis: dict[str, Any],
                            )-> None:
    """
    Plot of the trajectory
    """
    split_time = analysis["time/split_time"]
    forecast_end_time = analysis["time/forecast_end"]

    # arrays of unscaled, raw data
    y = analysis["y_raw"]
    ts = analysis["ts_raw"]
    pred = analysis["preds_raw"]

    ylabel = str(cfg.data.col)
    time_label = make_time_label(getattr(cfg.data.time, "time_col", None))

    chossen_y = str(cfg.data.col).replace("_", " ")
    ax_fit.plot(ts, y, label="Obs", linewidth=2)
    ax_fit.plot(ts, pred, label="Pred", linestyle="--", linewidth=2)

    # UQ: shade ±1σ uncertainty band if available
    if "preds_std_raw" in analysis:
        std = np.asarray(analysis["preds_std_raw"])
        ax_fit.fill_between(ts, pred - std, pred + std,
                            alpha=0.25, color="tab:orange", label="±1σ")

    # light shading for training and forecast regions
    if split_time is not None:
        ax_fit.axvspan(ts[0], split_time,
                       alpha=0.08, color="tab:blue")
        ax_fit.axvline(
            split_time,
            color="black",
            linestyle="--",
            linewidth=2.5,
            label="forecast start",)
    if forecast_end_time is not None:
        if split_time is not None:
            ax_fit.axvspan(split_time, forecast_end_time,
                           alpha=0.08, color="tab:orange")
        ax_fit.axvline(
            forecast_end_time,
            color="red",
            linestyle="--",
            linewidth=2.5,
            label="forecast end",)


    predictor = getattr(model, "predictor", None)
    if predictor is not None and hasattr(predictor, "plot_label"):
        pred_label = predictor.plot_label(model)
        pred_str = f"Predicted [{pred_label}]"
    else:
        pred_str = "Predicted"

    ax_fit.set_title(f"Observed [{chossen_y}] vs {pred_str} " )
    ax_fit.set_xlabel(f"{time_label}")
    #ax_fit.set_yscale("log")
    ax_fit.set_ylabel(ylabel)
    ax_fit.grid(True)
    ax_fit.legend(loc="upper left", fontsize=7)




def plot_test_fit(ax_fit,
                cfg: DictConfig,
                model: Any,
                analysis: dict[str, Any],
                )-> None:
    """
    Plot of the trajectories
    """
    chosen_observation = str(cfg.data.col).replace("_", " ")
    n_train = analysis["num_train"]
    time_label = make_time_label(getattr(cfg.data.time, "time_col", None))

    forecast_end_time = analysis["time/forecast_end"]

    ts = analysis["ts_raw"]
    pred = analysis["preds_raw"]
    observed = analysis["y_raw"]

    ts_test   = ts[n_train:]
    obs_test  = observed[n_train:]
    pred_test = pred[n_train:]

    ax_fit.plot(ts_test,  obs_test,  label="Obs",  linewidth=2)
    ax_fit.plot(ts_test,  pred_test, label="Pred", linestyle="--", linewidth=2)
    ax_fit.scatter(ts_test, pred_test, marker="*", s=80, color="tab:orange", zorder=5)
    if forecast_end_time is not None:
        ax_fit.axvline(
        forecast_end_time,
        color="black",
        linestyle="--",
        linewidth=2.5,)

    if hasattr(model.predictor, "plot_label"):
        pred_label = model.predictor.plot_label(model)
        pred_str = f"[{pred_label}]"
    else:
        pred_str= "Prediction"
    ax_fit.set_title(f"[{chosen_observation}] vs {pred_str} on test" )
    ax_fit.set_xlabel(f"{time_label}")
    ax_fit.set_ylabel(chosen_observation)
    ax_fit.grid(True)
    ax_fit.legend()



def plot_training_loss(ax,
                       cfg: DictConfig,
                       history: dict[str, Any],
                       )-> None:
    """
    Plot of the training loss
    """
    losses = None
    if isinstance(history, dict) and "train/loss" in history:
        losses = np.asarray(history["train/loss"])

    use_log_loss = True
    if losses is not None and losses.size > 1:
        use_log_loss = (
        np.all(losses > 0.0)
        and np.nanmax(losses) / np.nanmin(losses) > 10.0
    )
        if use_log_loss:
            ax.semilogy(losses)
        else:
            ax.plot(losses)

    train_name = str(cfg.training.name)
    loss_cfg   = cfg.training.loss
    if isinstance(loss_cfg, str):
        loss_name = loss_cfg
    elif hasattr(loss_cfg, "terms"):
        parts = [f"{t['fn']}×{t['weight']}" for t in loss_cfg.terms]
        loss_name = " + ".join(parts)
    else:
        target = str(getattr(loss_cfg, "_target_", "custom"))
        loss_name = target.rsplit(".", maxsplit=1)[-1]
    num_epochs = str(cfg.training.num_epochs)
    fin_epoch  = history.get("train/final_epoch", None)
    if fin_epoch is not None:
        ax.set_title(
            f"{[train_name]} training (ended @ {fin_epoch})")
    else:
        ax.set_title(
            f"{[train_name]} training (max {num_epochs})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"{[loss_name]} loss")
    ax.grid(True)






def plot_residual(ax,
                  analysis: dict[str, Any],
                  )-> None:
    """
    Plot of the residual difference between observed
    and predicted
    """
    ts = analysis["ts_raw"]
    pred = analysis["preds_raw"]
    observed = analysis["y_raw"]
    residual = pred - observed
    split_time = analysis["time/split_time"] if "time/split_time"  in analysis else None
    ax.plot(ts, residual, label="pred - obs")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)

    if split_time is not None:
        ax.axvline(split_time, color="black", linestyle="--", linewidth=2.0)

    ax.set_title("Residual difference")
    ax.set_xlabel("Time")
    ax.set_ylabel("Difference")
    ax.grid(True)
    ax.legend()




def save_latent_states(*,
                       cfg: DictConfig,
                       model: BaseODE,
                       analysis: dict[str, Any],
                       plots_dir: Path,
                       ) -> Path | None:
    """
    Every run with compartments saves plots/latent_states.png: one panel per latent state in
    observation units (plot_latent_states). Never shown, independent of the master panel.
    The renormalised master-panel plot shows shapes only, so a compartment that collapses to ~0
    (e.g. E and I in the predict-zero trap) looks the same as a healthy one there.

    Returns:
        save_path - the png written, or None for a NODE (family "node": no compartments)

    Args:
        cfg       - the run's config (architecture.family, data units and time column)
        model     - the trained model; model.prior.state_names names the panels
        analysis  - post-run analysis (grid_ts_raw, compartments_raw, time/split_time)
        plots_dir - the run's plots folder
    """
    if str(cfg.architecture.family).lower() == "node":
        return None

    counts = str(cfg.data.modelling_space.observation_space).lower() == "counts"
    save_path = plots_dir / "latent_states.png"
    fig = plot_latent_states(
        analysis["grid_ts_raw"],     # compartments are on the solver grid
        analysis["compartments_raw"],
        list(model.prior.state_names),
        split_time=analysis["time/split_time"],
        units="people" if counts else "fraction of population",
        time_label=make_time_label(getattr(cfg.data.time, "time_col", None)),
        title=f"[{cfg.architecture.name}] latent states on [{cfg.data.name}]",
        save_path=save_path,
    )
    plt.close(fig)
    return save_path


def plot_latent_states(ts: np.ndarray,
                       compartments: np.ndarray,
                       labels: list[str],
                       *,
                       split_time: float | None = None,
                       units: str = "people",
                       time_label: str = "time",
                       title: str | None = None,
                       save_path: Path | None = None,
                       ) -> plt.Figure:
    """
    One panel per latent state (compartment), two panels per row, each on its own y-axis in
    observation units. The training window is shaded and the forecast start marked in every panel.

    Takes plain arrays, so it also redraws a finished run from its results npz
    (grid_ts_raw, compartments_raw).

    Returns:
        fig - the figure; the caller closes it (plt.close(fig))

    Args:
        ts           - (T,) time points of the compartments
        compartments - (T, n_states) compartment values, e.g. analysis["compartments_raw"]
        labels       - n_states names, e.g. model.prior.state_names ("S", "E", "I", "R")
        split_time   - first forecast time point; None = no shading
        units        - y-axis label, e.g. "people" or "fraction of population"
        time_label   - x-axis label
        title        - figure title; None = no title
        save_path    - where to save the png; None = don't save

    Example:
        5 states (SEIAR) -> 3 rows x 2 columns, the sixth panel hidden
    """
    ts = np.asarray(ts)
    compartments = np.asarray(compartments)
    n_states = len(labels)
    if compartments.shape != (ts.shape[0], n_states):
        raise ValueError(f"compartments has shape {compartments.shape}, expected "
                         f"(len(ts), len(labels)) = ({ts.shape[0]}, {n_states})")

    n_cols = 2 if n_states > 1 else 1
    n_rows = int(np.ceil(n_states / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 2.6 * n_rows),
                             sharex=True, squeeze=False)
    axes = axes.ravel()

    for i, label in enumerate(labels):
        ax = axes[i]
        ax.plot(ts, compartments[:, i], linewidth=2)
        if split_time is not None:
            ax.axvspan(ts[0], split_time, alpha=0.08, color="tab:blue")
            ax.axvline(split_time, color="black", linestyle="--", linewidth=1.5)
        ax.set_title(label)
        ax.set_ylabel(units)
        # y-axis from 0 (or below, if a state goes negative) and no offset notation: otherwise S,
        # nearly constant near N, is zoomed into float32 rounding steps and looks like noise
        ax.set_ylim(bottom=min(0.0, float(np.nanmin(compartments[:, i]))))
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(True)

    # odd number of states: hide the spare panel, and put the x label on the lowest panel per column
    for ax in axes[n_states:]:
        ax.set_visible(False)
    for col in range(n_cols):
        lowest = max(i for i in range(n_states) if i % n_cols == col)
        axes[lowest].set_xlabel(time_label)
        axes[lowest].xaxis.set_tick_params(labelbottom=True)

    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_compartments_renorm(ax_state,
                    cfg: DictConfig,
                    model: Any,
                    analysis: dict[str, Any],
                    )->None:
    """
    plot latent states
    """
    del cfg
    #pop_scaled = model.N
    #target_scaler = model.target_scaler
    prior = getattr(model, "prior", None)
    labels = getattr(prior, "state_names", None)

    ts = analysis["grid_ts_raw"]     # compartments are on the solver grid
    sol = analysis["sol"]
    zs = sol["ys"] if isinstance(sol, dict) else sol.ys

    if labels is None or len(labels) != zs.shape[1]:
        labels = [f"z{i}" for i in range(zs.shape[1])]

    for i, label in enumerate(labels):
        zi = np.asarray(zs[:, i])
        zi_max = np.max(np.abs(zi)) + 1e-10
        ax_state.plot(ts, zi / zi_max, label=label)

    # for i, label in enumerate(labels):
    #     zi_raw = target_scaler.inverse_transform(np.asarray(zs[:, i]))
    #     ax_state.plot(ts, zi_raw, label=label)

    #ax_state.set(ylabel=r'count', yscale='log')
    ax_state.set(ylabel="Re-normalised latent states")
    ax_state.legend(loc="upper left", fontsize=7)
    ax_state.grid(True)
    ax_state.set_title(f" Renormalised Latent states {list(labels)}")






def plot_correction_components(ax,
                               analysis: dict[str, Any],
                               column: int = 0,
                               perturbative: bool = False,
                               ) -> None:
    """
    Plot base object, corrected object, and correction term for one active
    correction index, from the arrays post_run_analysis saves for every UDE:

        base_values_traj    the uncorrected object (process, parameter or derivative)
        correction_traj     corrected - base
        base + correction   the corrected object

    column picks which corrected object to plot: its position in active_idx.

    base / corrected object go on the left axis. The right axis shows the
    multiplier (corrected / base) for perturbative interactions, where the
    correction is proportional to the base and would just retrace the corrected
    curve; otherwise the correction itself.
    """
    base_all = analysis.get("base_values_traj")
    correction_all = analysis.get("correction_traj")
    if (base_all is None or correction_all is None
            or column >= np.asarray(correction_all).shape[-1]):
        ax.set_title("Correction components")
        ax.text(0.5, 0.5, "No correction found",
                ha="center", va="center", transform=ax.transAxes)
        return

    ts = np.asarray(analysis["grid_ts_raw"])     # corrections are on the solver grid
    base = np.asarray(base_all)[:, column]
    correction = np.asarray(correction_all)[:, column]
    corrected = base + correction

    labels = analysis.get("correction_labels")
    label = (str(np.asarray(labels).ravel()[column]) if labels is not None
             else f"correction {column}")

    # left axis: base / corrected object
    ax.plot(ts, base, label=f"{label} base")
    ax.plot(ts, corrected, label=f"{label} corrected")
    ax.set_xlabel("Time")
    ax.set_ylabel(label)
    ax.grid(True)

    # right axis: multiplier or correction, with a dotted line at "no correction"
    if perturbative:
        right, right_label, neutral = corrected / (base + 1e-10), "multiplier (corrected / base)", 1.0
    else:
        right, right_label, neutral = correction, "correction (corrected - base)", 0.0
    ax2 = ax.twinx()
    ax2.plot(ts, right, linestyle="--", color="tab:green", label=f"{label} {right_label}")
    ax2.axhline(neutral, color="tab:green", linestyle=":", linewidth=0.8)
    ax2.margins(y=0.1)
    ax2.set_ylabel(right_label)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="best")

    ax.set_title(f"{label}: base / corrected / correction")






def get_solution_arrays(analysis: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ts, ys from either:
        Diffrax Solution
    """
    sol = analysis["sol"]

    if isinstance(sol, dict):
        ts = np.asarray(sol["ts"])
        ys = np.asarray(sol["ys"])
    else:
        ts = np.asarray(sol.ts)
        ys = np.asarray(sol.ys)

    if ys.ndim == 1:
        ys = ys[:, None]

    return ts, ys



def _save_panel(plots_dir: Path | None, name: str, plot_fn, *args, **kwargs) -> None:
    """
    Saves one master-panel plot on its own, as plots_dir / name. Called for every panel
    whenever the master panel is drawn (no flag); does nothing without a plots_dir.

    Args:
        plots_dir - the run's plots folder; None: nothing is saved
        name      - file name, e.g. "fit.png"
        plot_fn   - the panel's plotting function, called as plot_fn(ax, *args, **kwargs)
    """
    if plots_dir is None:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_fn(ax, *args, **kwargs)
    fig.tight_layout()
    fig.savefig(Path(plots_dir) / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


#---------------------------------------------------#
# Any sweep (e.g. an Optuna search): every run's trajectory, and its swept values vs its errors
#---------------------------------------------------#

def _override_value(value: str) -> Any:
    """
    Returns:
        value - as a float if it is a number (e.g. "0.004"), otherwise the text unchanged

    Args:
        value - one override's value, as written on the command line
    """
    try:
        return float(value)
    except ValueError:
        return value


def load_sweep_runs(sweep_dir: str | Path) -> list[dict[str, Any]]:
    """
    Read every finished job of a sweep straight from its run folder (not from an aggregate):
    what it was started with (its overrides) and what came out.

    Returns:
        runs - one dict per finished job, sorted by job number:
               {"job": job number (the folder name),
                "overrides": {key: value} from hydra_config/overrides.yaml, numbers as floats,
                "ts", "y_obs", "preds": time points, observed data, the job's prediction,
                "split_t": first forecast time point (nan if not saved),
                "train_loss_final": last training loss (what an Optuna search minimises),
                "forecast_rel_rmse": forecast-window error (nan if not saved)}
               Jobs without a results file (failed or killed) are left out.

    Args:
        sweep_dir - the multirun folder, e.g. multirun/2026-11-07/20-16-54
    """
    # imported here: load_run builds models, which plotting.py doesn't need otherwise
    from src.utils.load_run import load_hydra_run  # pylint: disable=import-outside-toplevel

    runs = []
    for job_dir in Path(sweep_dir).iterdir():
        if not (job_dir.is_dir() and job_dir.name.isdigit() and any(job_dir.glob("*_results.npz"))):
            continue
        run = load_hydra_run(job_dir)
        results = run.results
        overrides = {}
        for override in run.overrides:
            key, _, value = override.lstrip("+~").partition("=")
            overrides[key] = _override_value(value)

        def scalar(key: str) -> float:
            return float(results[key]) if key in results else float("nan")

        info_path = job_dir / "run_info.json"
        link = (json.loads(info_path.read_text(encoding="utf-8")).get("link", "unknown")
                if info_path.exists() else "unknown")

        runs.append({
            "job": int(job_dir.name),
            "link": link,
            "overrides": overrides,
            "ts": np.asarray(results["ts_raw"]),
            "y_obs": np.asarray(results["y_raw"]),
            "preds": np.asarray(results["preds_raw"]),
            "split_t": scalar("time/split_time"),
            "train_loss_final": float(np.asarray(results["train/loss"])[-1]),
            "forecast_rel_rmse": scalar("forecast/rel_rmse"),
        })
    return sorted(runs, key=lambda r: r["job"])


def _short_key(key: str) -> str:
    """
    Returns:
        short - a short label for an override key: a z0 entry by its compartment
                (priors.z0.E.value -> E), otherwise its last part
                (training.optimizer.learning_rate.init_value -> init_value -> learning_rate)

    Args:
        key - an override key
    """
    parts = key.split(".")
    if parts[-1] in ("value", "init_value") and len(parts) > 1:
        return parts[-2]
    return parts[-1]


def swept_numeric_keys(runs: list[dict[str, Any]]) -> list[str]:
    """
    Returns:
        keys - override keys that are numbers in every run and differ between runs, in the order
               they first appear (e.g. the learning rate, E0, I0 of an Optuna search)

    Args:
        runs - from load_sweep_runs
    """
    keys = []
    for run in runs:
        for key in run["overrides"]:
            if key not in keys:
                keys.append(key)
    return [key for key in keys
            if all(isinstance(r["overrides"].get(key), float) for r in runs)
            and len({r["overrides"][key] for r in runs}) > 1]


def plot_sweep_trajectories(runs: list[dict[str, Any]],
                            *,
                            label_keys: list[str] | None = None,
                            data_factor: float = 1.5,
                            max_legend: int = 20,
                            n_best: int = 5,
                            y_label: str = "observed",
                            show: bool = True,
                            save_path: str | Path | None = None) -> int:
    """
    Observed data and every run's prediction, one line per run. Up to max_legend runs: one colour
    each, all in the legend (job number and swept values). More runs: coloured by final training
    loss (colour bar), only the n_best lowest-loss runs in the legend. The y-axis is fixed to the data: 0 up to data_factor x the largest observed value, so
    a run that blows up leaves the top of the plot instead of squashing the others flat; the title
    says how many go above. Only the view changes, not the data.

    Returns:
        n_above - number of runs whose prediction goes above the plotted range (or isn't finite)

    Args:
        runs        - from load_sweep_runs
        label_keys  - override keys to show in the legend; None = swept_numeric_keys(runs)
        data_factor - top of the y-axis as a multiple of the largest observed value
        max_legend  - up to this many runs, every run gets its own legend entry
        n_best      - with more runs, how many lowest-loss runs are named in the legend
        y_label     - y-axis label
        show        - open the plot window
        save_path   - where to save the png; None = don't save

    Example:
        runs = load_sweep_runs("multirun/2026-11-07/20-16-54")
        plot_sweep_trajectories(runs, show=False, save_path="trajectories.png")
    """
    if not runs:
        raise ValueError("no finished jobs to plot")
    if label_keys is None:
        label_keys = swept_numeric_keys(runs)

    ts, y_obs, split_t = runs[0]["ts"], runs[0]["y_obs"], runs[0]["split_t"]
    y_max = data_factor * float(np.nanmax(y_obs))
    # a run counts as above the plot if any of its predictions is above y_max or not finite
    n_above = sum(bool(np.any(~np.isfinite(r["preds"]) | (r["preds"] > y_max))) for r in runs)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(ts, y_obs, color="black", linewidth=2.5, label="observed", zorder=5)

    def label(run: dict[str, Any]) -> str:
        # "job 3  (learning_rate=0.0044, E=44.5)": a z0 entry's value is named by its compartment
        values = ", ".join(f"{_short_key(key)}={run['overrides'][key]:.3g}" for key in label_keys)
        return f"job {run['job']}" + (f"  ({values})" if values else "")

    if len(runs) <= max_legend:
        # few runs: one colour each, every run in the legend
        colors = plt.get_cmap("tab20")
        for i, run in enumerate(runs):
            ax.plot(run["ts"], run["preds"], color=colors(i % 20), linewidth=1.2, linestyle="--",
                    label=label(run))
    else:
        # many runs: colour by final training loss (colour bar); only the best few in the legend
        loss = np.log10([r["train_loss_final"] for r in runs])
        norm = plt.Normalize(np.nanmin(loss), np.nanmax(loss))
        cmap = plt.get_cmap("viridis_r")
        best = set(np.argsort(loss)[:n_best].tolist())
        for i in np.argsort(-loss):          # worst first, best drawn on top
            run = runs[i]
            ax.plot(run["ts"], run["preds"], color=cmap(norm(loss[i])), linestyle="--",
                    linewidth=1.8 if i in best else 0.9, alpha=1.0 if i in best else 0.6,
                    label=("best: " + label(run)) if i in best else None)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01,
                     label="log10 final training loss")

    if np.isfinite(split_t):
        ax.axvline(split_t, color="black", linestyle=":", linewidth=1.8, label="forecast start")
        ax.axvspan(ts[0], split_t, alpha=0.05, color="steelblue")
        ax.axvspan(split_t, ts[-1], alpha=0.05, color="orange")

    ax.set_ylim(min(0.0, float(np.nanmin(y_obs))), y_max)
    title = f"Sweep: observed vs each run's prediction (y-axis up to {data_factor:g}x the data)"
    if n_above:
        title += f" — {n_above} of {len(runs)} runs go above the plot"
    ax.set_title(title)
    ax.set_xlabel("Day")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)
    # legend outside on the right, more columns for many runs
    if len(runs) <= max_legend:
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    else:
        ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return n_above


def plot_sweep_parcoords(runs: list[dict[str, Any]],
                         *,
                         keys: list[str] | None = None,
                         color: str = "train_loss_final",
                         save_path: str | Path | None = None,
                         show: bool = False) -> Path | None:
    """
    Parallel coordinates of a sweep: one line per run, crossing its swept values and ending at its
    final training loss and forecast error, coloured by `color`. Interactive (plotly html):
    dragging along an axis keeps only the runs in that range, e.g. select low losses to see
    which learning rates / starts they came from. Swept values that are all positive and span
    more than a factor 10 are on log10 axes, as are both errors.

    Returns:
        save_path - the html written (None if not saved)

    Args:
        runs      - from load_sweep_runs
        keys      - override keys to draw as axes; None = swept_numeric_keys(runs)
        color     - "train_loss_final" (what an Optuna search minimises) or "forecast_rel_rmse"
        save_path - where to write the html; None = don't save
        show      - open it in the browser
    """
    import plotly.graph_objects as go   # pylint: disable=import-outside-toplevel

    if not runs:
        raise ValueError("no finished jobs to plot")
    if keys is None:
        keys = swept_numeric_keys(runs)

    dimensions = []
    for key in keys:
        values = np.array([r["overrides"][key] for r in runs])
        log = bool(np.all(values > 0) and values.max() / values.min() > 10)
        short = _short_key(key)
        dimensions.append(dict(label=f"log10 {short}" if log else short,
                               values=np.log10(values) if log else values))
    errors = {name: np.log10(np.array([r[name] for r in runs]))
              for name in ("train_loss_final", "forecast_rel_rmse")}
    for name, values in errors.items():
        dimensions.append(dict(label=f"log10 {name}", values=values))

    fig = go.Figure(go.Parcoords(
        line=dict(color=errors[color], colorscale="Viridis_r", showscale=True,
                  colorbar=dict(title=f"log10 {color}")),
        dimensions=dimensions,
    ))
    fig.update_layout(title=f"Sweep: {len(runs)} runs, swept values vs errors "
                            f"(drag on an axis to select)")
    if save_path is not None:
        save_path = Path(save_path)
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return save_path


def _latest_multirun(root: str | Path = "multirun") -> Path:
    """
    Returns:
        sweep_dir - the newest multirun/<date>/<time> folder that has job folders

    Args:
        root - the multirun root folder
    """
    candidates = [d for d in Path(root).glob("*/*") if d.is_dir()
                  and any(c.is_dir() and c.name.isdigit() for c in d.iterdir())]
    if not candidates:
        raise FileNotFoundError(f"no multirun folders with job folders under {root}/")
    # by name, not modification time: <date>/<time> (YYYY-MM-DD/HH-MM-SS) sorts in time order,
    # while writing into an old folder (e.g. aggregating it again) would change its mtime
    return max(candidates, key=lambda d: (d.parent.name, d.name))


if __name__ == "__main__":
    # Plots of a sweep, saved into its folder: every run's trajectory (y-axis fixed to the data)
    # and parallel coordinates (swept values vs final training loss and forecast error).
    #   uv run python -m src.utils.plotting                       (the latest multirun)
    #   uv run python -m src.utils.plotting multirun/2026-11-07/20-16-54
    #   uv run python -m src.utils.plotting --data-factor 3       (taller y-axis)
    import argparse
    parser = argparse.ArgumentParser(description="Plot every run of a sweep.")
    parser.add_argument("sweep_dir", nargs="?", default=None,
                        help="multirun folder; default: the latest under multirun/")
    parser.add_argument("--data-factor", type=float, default=1.5,
                        help="top of the y-axis as a multiple of the largest observed value")
    parser.add_argument("--show", action="store_true", help="also open the plots")
    args = parser.parse_args()

    sweep = Path(args.sweep_dir) if args.sweep_dir else _latest_multirun()
    sweep_runs = load_sweep_runs(sweep)
    # the UDE link in the file names, e.g. sweep_parcoords_expm1.html, so runs with different
    # links can be told apart ("mixed" if the sweep's runs used different links)
    links = {r["link"] for r in sweep_runs}
    tag = links.pop() if len(links) == 1 else "mixed"
    trajectories = sweep / f"sweep_trajectories_data_range_{tag}.png"
    above = plot_sweep_trajectories(sweep_runs, data_factor=args.data_factor, show=args.show,
                                    save_path=trajectories)
    parcoords = plot_sweep_parcoords(sweep_runs, save_path=sweep / f"sweep_parcoords_{tag}.html",
                                     show=args.show)
    print(f"saved {trajectories}  ({above} runs above the plot)\nsaved {parcoords}")
