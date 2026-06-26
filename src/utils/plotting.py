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
        _save_panel(plots_dir / "fit.png",         plot_observed_predicted, cfg, model, analysis)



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
    if model_family == "ncde":
        plot_ncde_latents(ax_three, analysis)
        #plot_ncde_diagnostics(ax_state, analysis)

    elif model_name == "mlp":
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

    if model_family == "ncde":
        plot_ncde_diagnostics(ax_four, analysis)
    elif model_family in ("mlp","node"):
        plot_residual(ax_four, analysis)
    else:
        plot_flow_components(ax_four,analysis,flow_idx=0)
        if cfg.experiments.plotting.save_individual:
            _save_panel(plots_dir / "four.png", plot_flow_components, analysis, flow_idx=0)



    #----------------------------------------#
    # 5 norms on final trajectory
    #----------------------------------------#

    if model_family == "ncde":
        plot_ncde_forecast_diagnostics(ax_five, analysis)
    elif model_name == "mlp":
        plot_test_fit(
            ax_five,
            cfg,
            model,
            analysis,
        )
    else:
        plot_training_diagnostics(
            ax_five,
            cfg,
            history,
        )
        if cfg.experiments.plotting.save_individual:
            _save_panel(plots_dir / "four.png",     plot_training_diagnostics, cfg, history)



    #----------------------------------------#
    # Master panel title
    #----------------------------------------#
    fig.suptitle(f"{[model_name]}-{[model_family]} on {[data]} run on {[run_time]}", fontsize=14)
    fig.tight_layout()

    # saving
    if  plots_dir is not None:
        fig.savefig(str(master_path), dpi=200, bbox_inches="tight")

    # display while running
    if show:
        plt.show()
    else:
        plt.close(fig)













def make_time_label(time_kind: str) -> str:
    """
    helper to pull label from dataset
    """
    time_kind = time_kind.lower()

    if time_kind in ["date", "dates"]:
        return "Time (days)"
    if time_kind == "index":
        return "Time index"
    if time_kind == "numeric":
        return "Time"
    return "Time"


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
    time_label = make_time_label(cfg.data.time.kind)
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
    time_label = make_time_label(cfg.data.time.kind)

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
    time_label = make_time_label(cfg.data.time.kind)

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
    time_label = make_time_label(cfg.data.time.kind)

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
        pred_str = f"Prediction [{pred_label}]"
    else:
        pred_str = "Prediction"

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
    time_label = make_time_label(cfg.data.time.kind)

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



def plot_residual_hist(ax,
                       analysis: dict[str, Any],
                       )-> None:
    """
    Histogram of residuals: pred - obs
    """
    pred = analysis["preds_raw"]
    observed = analysis["y_raw"]
    residual = pred - observed

    ax.hist(residual, bins=30)
    ax.set_title("Residual distribution")
    ax.set_xlabel("Error (pred - obs)")
    ax.set_ylabel("Count")
    ax.grid(True)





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
            f"{[train_name]} training (ended @ {[fin_epoch]})")
    else:
        ax.set_title(
            f"{[train_name]} training (max {[num_epochs]})")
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




def plot_training_diagnostics(ax,
                        cfg: DictConfig,
                        history: dict[str, Any],
                        )->None:
    """
    Plot diagnostics recorded during training, against epoch.
    """
    del cfg
    epochs = np.asarray(history.get("diag/epoch", []))

    if epochs.size == 0:
        ax.set_title("Training diagnostics")
        ax.text(
            0.5, 0.5,
            "No epochs",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    found_diags = False
    _diag_suffixes = ("_ratio_mean", "_relative_delta_mean", "_delta_mean", "_rel_delta_mean")
    chosen_diagnostics = sorted(
        k for k in history
        if k.startswith("diag/") and k.endswith(_diag_suffixes)
    )

    for key in chosen_diagnostics:
        label = key.replace("diag/", "").replace("_mean", "").replace("_", " ")
        ax.plot(epochs, np.asarray(history[key]), label=label)
        found_diags = True

    if found_diags:
        ax.set_title("Training diagnostics")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean diagnostic")
        #ax.set_yscale("log")
        ax.grid(True)
        ax.legend()
    else:
        ax.set_title("Training diagnostics")
        ax.text(
            0.5, 0.5,
            "No training diagnostics available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])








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



def plot_beta_time(ax_beta,
                   model: Any,
                   analysis: dict[str, Any],
                   )-> None:
    """
    plot beta over time
    """
    sol = analysis["sol"]
    ts_scaled = np.asarray(sol.ts)
    beta_model = getattr(model, "beta_model", None)
    if beta_model is None:
        ax_beta.set_title("No beta_model available")
        return
    beta_vals = np.asarray(
        [beta_model(float(t)) for t in ts_scaled]
        )
    ax_beta.plot(ts_scaled, beta_vals, c='k')
    ax_beta.set(xlabel='$t$ (days)', ylabel=r'$\beta(t)$')
    ax_beta.grid(True)



def plot_final_trajectory_diagnostics(
            ax,
            analysis: dict[str, Any],
            quantity: str = "ratio",) -> None:
    """
    uses a flag for deciding the type of UDE
    """
    diagnostics = extract_diagnostics(analysis)

    ts = analysis["ts_raw"]
    plotted = False

    for key, value in diagnostics.items():
        if key.endswith(f"/{quantity}") or key.endswith(f"_{quantity}"):
            label = key.replace("/", " ").replace("_", " ")
            ax.plot(ts, value, label=label)
            plotted = True

    if plotted:
        if quantity == "ratio":
            ax.axhline(1.0, linestyle="--", linewidth=1.0)
        ax.set_title(f"Final trajectory diagnostics: {quantity}")
        ax.set_xlabel("Time")
        ax.set_ylabel(quantity)
        ax.grid(True)
        ax.legend(fontsize=8)
    else:
        ax.set_title("Final trajectory diagnostics")
        ax.text(0.5, 0.5, f"No {quantity} diagnostics",
                ha="center", va="center", transform=ax.transAxes)



def plot_flow_components(ax,
                         analysis: dict[str, Any],
                         flow_idx: int = 0,
                         ) -> None:
    """
    Plot base flow, modulated flow, and modulator for one flow.
    base and modulated flow go on the left axis.
    modulator goes on the right axis.
    """
    diagnostics = extract_diagnostics(analysis)

    ts = np.asarray(analysis["ts_raw"])

    # try slash-style names first
    base = diagnostics.get(f"flow_{flow_idx}/base", None)
    mod_flow = diagnostics.get(f"flow_{flow_idx}/mod_flow", None)
    modulator = diagnostics.get(f"flow_{flow_idx}/modulator", None)

    # fallback in case your keys are underscore-style
    if base is None:
        base = diagnostics.get(f"flow_{flow_idx}_base", None)
    if mod_flow is None:
        mod_flow = diagnostics.get(f"flow_{flow_idx}_mod_flow", None)
    if modulator is None:
        modulator = diagnostics.get(f"flow_{flow_idx}_modulator", None)

    if base is None and mod_flow is None and modulator is None:
        # fall back to deriv-level keys (interaction_level=deriv)
        deriv_keys = sorted(k for k in diagnostics if k.startswith("deriv_") and k.endswith("_prior"))
        if flow_idx < len(deriv_keys):
            state = deriv_keys[flow_idx].replace("deriv_", "").replace("_prior", "")
            base      = diagnostics.get(f"deriv_{state}_prior")
            mod_flow  = diagnostics.get(f"deriv_{state}_total")
            modulator = diagnostics.get(f"deriv_{state}_correction")
            ax.set_title(f"Deriv {state} components")
        else:
            ax.set_title(f"Flow {flow_idx} components")
            ax.text(0.5, 0.5, "No flow diagnostics found",
                    ha="center", va="center", transform=ax.transAxes)
            return

    # left axis: actual flows
    if base is not None:
        ax.plot(ts, base, label=f"flow {flow_idx} base")
    if mod_flow is not None:
        ax.plot(ts, mod_flow, label=f"flow {flow_idx} mod flow")

    ax.set_xlabel("Time")
    ax.set_ylabel("flow magnitude")
    ax.grid(True)

    # right axis: modulator
    if modulator is not None:
        ax2 = ax.twinx()
        ax2.plot(ts, modulator, linestyle="--", label=f"flow {flow_idx} modulator")
        ax2.set_ylabel("multiplier")

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="best")
    else:
        ax.legend(fontsize=8, loc="best")

    ax.set_title(f"Flow {flow_idx}: base / modulated / modulator")




def plot_ncde_diagnostics(ax, analysis):
    """
    Plot final-trajectory diagnostics for an NCDE.
    """
    diagnostics = extract_diagnostics(
        analysis,
        prefixes=("diagnostics_train/",),
    )


    ts = np.asarray(analysis["ts_raw"])[: analysis["num_train"]]
    keys = ["vf_norm", "dz_norm", "z_norm", "dX_dt_norm"]


    has_any = False

    for key in keys:
        if key in diagnostics:
            ax.plot(ts, diagnostics[key], label=key)
            has_any = True

    if has_any:
        ax.set_title("NCDE train diagnostics")
        ax.set_xlabel("Time")
        ax.set_ylabel("Norm")
        ax.set_yscale("log")
        ax.grid(True)
        ax.legend(fontsize=8)
    else:
        ax.set_title("NCDE train diagnostics")
        ax.text(0.5, 0.5, "No NCDE diagnostics", ha="center", va="center",
                transform=ax.transAxes)


def plot_ncde_latents(ax, analysis: dict[str, Any]) -> None:
    """
    Plot NCDE latent states over train + forecast.
    """
    ts_raw = np.asarray(analysis["ts_raw"])
    _, zs = get_solution_arrays(analysis)

    n_train = int(analysis["num_train"])

    for i in range(zs.shape[1]):
        ax.plot(ts_raw, zs[:, i], label=f"z{i}")

    ax.axvline(
        ts_raw[n_train - 1],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="forecast start",
    )

    ax.set_title("NCDE latent states")
    ax.set_xlabel("Time")
    ax.set_ylabel("Latent state")
    ax.grid(True)
    ax.legend(fontsize=8)


def plot_ncde_channel_norms(ax, analysis):
    """
    NCDE channel norms
    """
    diagnostics = extract_diagnostics(
        analysis,
        prefixes=("diagnostics_train/",),
    )
    channel_norms = diagnostics.get("channel_norms", None)
    # channel_norms = np.asarray(diagnostics["channel_norms"]) if "channel_norms" in diagnostics else None

    if channel_norms is None:
        ax.set_title("NCDE channel norms")
        ax.text(
            0.5, 0.5,
            "No channel norms available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    n_train = int(analysis["num_train"])
    ts = np.asarray(analysis["ts_raw"])[:n_train]

    if channel_norms.ndim == 1:
        channel_norms = channel_norms[:, None]

    n_channels = channel_norms.shape[1]
    for j in range(n_channels):
        ax.plot(ts, channel_norms[:, j], label=f"channel {j}")

    ax.set_title("NCDE channel norms")
    ax.set_xlabel("Time")
    ax.set_ylabel("Norm")
    ax.set_yscale("log")
    ax.grid(True)
    ax.legend()


def plot_ncde_forecast_diagnostics(ax, analysis: dict[str, Any]) -> None:
    """
    Plot NODE forecast diagnostics after the NCDE encoding window.
    """
    diagnostics = extract_diagnostics(
        analysis,
        prefixes=("diagnostics_forecast/",),
    )

    n_train = int(analysis["num_train"])
    ts = np.asarray(analysis["ts_raw"])[n_train:]

    keys = ["forecast/node_rhs_norm", "forecast/z_norm", "node_rhs_norm", "z_norm"]
    plotted = False

    for key in keys:
        if key in diagnostics:
            label = key.replace("forecast/", "")
            ax.plot(ts, diagnostics[key], label=label)
            plotted = True

    if plotted:
        ax.set_title("NODE forecast diagnostics")
        ax.set_xlabel("Time")
        ax.set_ylabel("Norm")
        ax.set_yscale("log")
        ax.grid(True)
        ax.legend(fontsize=8)
    else:
        ax.set_title("NODE forecast diagnostics")
        ax.text(0.5, 0.5, "No forecast diagnostics", ha="center", va="center",
                transform=ax.transAxes)



def extract_diagnostics(
        analysis: dict[str, Any],
        prefixes: tuple[str, ...] = (
            "diagnostics/",
            "diagnostics_trained/",
            "diagnostics_trained_model/",
            "diagnostics_train/",
            "diagnostics_forecast/",
        ),
        ) -> dict[str, np.ndarray]:
    """
    Pull diagnostic arrays out of the analysis dict and remove storage prefixes.

    Example:
        diagnostics_trained_model/flow_0_ratio
    becomes:
        flow_0_ratio
    """
    diagnostics: dict[str, np.ndarray] = {}

    for key, value in analysis.items():
        if not key.startswith(prefixes):
            continue

        clean_key = key
        for prefix in prefixes:
            clean_key = clean_key.replace(prefix, "")

        diagnostics[clean_key] = np.asarray(value)

    return diagnostics





def get_solution_arrays(analysis: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ts, ys from either:
        Diffrax Solution
        NCDE solution dict {"ts": ..., "ys": ...}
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
