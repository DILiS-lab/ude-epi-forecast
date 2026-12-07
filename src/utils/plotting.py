"""
Plotting script
"""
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
    if cfg.experiments.plotting.save_individual:
        _save_panel(plots_dir / "fit.png",  plot_observed_predicted, cfg, model, analysis)



    #----------------------------------------#
    # 2) Training
    #----------------------------------------#

    plot_training_loss(ax_loss,
                       cfg,
                       history)
    if cfg.experiments.plotting.save_individual:
        _save_panel(plots_dir / "loss.png",        plot_training_loss, cfg, history)


    #----------------------------------------#
    # 3) State trajectories
    #----------------------------------------#
    if model_name == "mlp":
        plot_dataset_subsets(ax_three, cfg, exp_data)
    else:
        #plot_compartments_normalised(ax_state, cfg,model,analysis)
        #plot_compartments(ax_state, cfg, model, analysis)
        plot_compartments_renorm(ax_three, cfg, model, analysis)
        if cfg.experiments.plotting.save_individual:
            _save_panel(plots_dir / "three.png", plot_compartments_renorm, cfg, model, analysis)



    #----------------------------------------#
    # 4)
    #----------------------------------------#

    if model_family in ("mlp","node"):
        plot_residual(ax_four, analysis)
    else:
        perturbative = getattr(model, "interaction_type", None) == "perturbative"
        plot_correction_components(ax_four, analysis, column=0, perturbative=perturbative)
        if cfg.experiments.plotting.save_individual:
            _save_panel(plots_dir / "four.png", plot_correction_components, analysis,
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
        if cfg.experiments.plotting.save_individual:
            _save_panel(plots_dir / "five.png", plot_residual, analysis)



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
    ts = analysis["ts_raw"]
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
    ts = analysis["ts_raw"]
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
        analysis  - post-run analysis (ts_raw, compartments_raw, time/split_time)
        plots_dir - the run's plots folder
    """
    if str(cfg.architecture.family).lower() == "node":
        return None

    counts = str(cfg.data.modelling_space.observation_space).lower() == "counts"
    save_path = plots_dir / "latent_states.png"
    fig = plot_latent_states(
        analysis["ts_raw"],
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
    (ts_raw, compartments_raw).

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

    ts = analysis["ts_raw"]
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

    ts = np.asarray(analysis["ts_raw"])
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



def _save_panel(path, plot_fn, *args, **kwargs)-> None:
    """
    Want to save each panel
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_fn(ax, *args, **kwargs)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
