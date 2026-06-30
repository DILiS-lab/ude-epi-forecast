"""
This module contains functions for logging results as well as simulation parameters
on Weights and Biases and MLflow.
"""
from pathlib import Path
from typing import Dict,Any
from collections.abc import Mapping, Callable
from jaxtyping import Array, Float
import jax.numpy as jnp
import numpy as np
import wandb
import mlflow
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import src.utils.printing_reporting as print_rep

LogCallback = Callable[[dict[str, Any]], None]


class Tee:
    """
    Splits writes across two streams simultaneously.

    Used in run_forecast.py to redirect sys.stdout and sys.stderr so that
    terminal output is also captured in the Hydra run log file:

        sys.stdout = Tee(sys.__stdout__, log_file)
        sys.stderr = Tee(sys.__stderr__, log_file)

    __getattr__ falls through to the original stream so file-like attributes
    (e.g. fileno, encoding) still work for libraries that inspect sys.stdout.
    """
    def __init__(self, original, log_file):
        self._original = original
        self._log_file = log_file

    def write(self, msg):
        self._original.write(msg)
        self._log_file.write(msg)

    def flush(self):
        self._original.flush()
        self._log_file.flush()

    def __getattr__(self, attr):
        return getattr(self._original, attr)


def _flatten_dict(d: dict, prefix: str = "", sep: str = "/") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key, sep))
        else:
            out[key] = v
    return out

def compute_metrics(epoch: int,
                    train_loss: float | Float[Array, ""],
                    model: Any,
                    ) -> Dict[str,float]:
    """
    computes elementary progress metrics
    """
    metrics : Dict[str, float] =  {
            "train/loss" : float(train_loss),
            "train/rmse" : float(jnp.sqrt(train_loss)) if float(train_loss) >= 0 else float("nan"),
            "train/epoch": int(epoch)
        }
    # initial condition
    init_name , init_obj = print_rep.get_initial_cond(model)
    if init_obj is not None:
        flat = jnp.asarray(init_obj).reshape(-1)
        if flat.size == 1:
            metrics[f"model/{init_name}"] = float(flat[0])
        else:
            for i in range(int(flat.size)):
                metrics[f"model/{init_name}_{i}"] = float(flat[i])

    ### latent at t=0
    z0 = print_rep.get_initial_latent_state(model)
    if z0 is not None:
        z0 = jnp.asarray(z0).reshape(-1)
        if z0.size == 1:
            metrics["model/z0"] = float(z0[0])
        else:
            for i in range(int(z0.size)):
                metrics[f"model/z0_{i}"] = float(z0[i])

    ## prior parameters
    # checks model and failing that checks prior
    if hasattr(model, "prior"):
        params = print_rep.get_kinetic_parameters(model)
        for name, value in params.items():
            metrics[f"model/{name}"] = float(value)

    return metrics


def init_wandb(cfg: DictConfig) -> LogCallback:
    """
    Initialises a Weights and Biases run.
    """
    cfg_dict : Any = OmegaConf.to_container(cfg, resolve=True)
    run_dir = str(HydraConfig.get().runtime.output_dir)

    tags = [
        str(cfg.data.name),
        str(cfg.training.name),
        str(cfg.architecture.name),
    ]

    #run_name = f"{cfg.architecture.name}_{cfg.data.name}_seed{cfg.experiments.seed}"

    wb_run = wandb.init(
        project="neural_ode",
        mode=cfg.experiments.wandb.mode,
        config=cfg_dict,
        group=f"{cfg.preset_name}_{cfg.data.name}",
        job_type=str(cfg.architecture.name),
        #name=run_name,
        tags=tags,
        dir=run_dir,
    )

    wb_run.summary["hydra_output_dir"] = run_dir
    wb_run.summary["seed"] = int(cfg.experiments.seed)
    log_callback = wb_run.log
    return log_callback




def log_run_wandb(*,
                cfg: DictConfig,
                wandb_store: Mapping[str, Any],
                plots_dir: str | Path,
                lightweight: bool = False,
                ) -> None:
    """
    Log post-run analysis to W&B.

    Always logs scalar summaries to wandb.summary (comparable across runs in tables/sweeps).

    If not lightweight:
      - traj/* step metrics (traj/obs, traj/pred, traj/resid vs traj/t) — overlayable across runs
      - forecast line_series chart — single-run overlay of predicted vs observed
      - master_panel image if it exists on disk
    """
    plots_dir = Path(plots_dir)
    model_name = str(cfg.architecture.name).lower().replace(" ", "_")
    master_path = plots_dir / f"master_panel_{model_name}.png"

    # scalar summaries → wandb.summary (visible in run tables and sweep comparisons)
    for k, v in wandb_store.items():
        if np.isscalar(v) or (isinstance(v, (int, float, str))):
            wandb.summary[k] = v

    if not lightweight:
        #----------#
        # for certain sweeps we don't need to store or care about the
        # final trajectories
        # we call this lightweight - running
        ts_raw = np.asarray(wandb_store["ts_raw"]).reshape(-1)
        preds_raw = np.asarray(wandb_store["preds_raw"]).reshape(-1)
        observed_raw = np.asarray(wandb_store["y_raw"]).reshape(-1)

        # traj/* uses traj/t as its x-axis instead of the default training step
        wandb.define_metric("traj/t")
        wandb.define_metric("traj/*", step_metric="traj/t")

        # per-timestep metrics: overlayable across runs in W&B charts
        for t, o, p in zip(ts_raw, observed_raw, preds_raw):
            wandb.log({
                "traj/t": float(t),
                "traj/obs": float(o),
                "traj/pred": float(p),
                "traj/resid": float(p - o),
            })

        # single-run overlay chart of predicted vs observed (not cross-run comparable)
        wandb.log({
            "forecast": wandb.plot.line_series(
                xs=ts_raw,
                ys=[observed_raw, preds_raw],
                keys=["observed", "predicted"],
            )})


        ### not useful!
        # prediction_table = wandb.Table(
        #     data=[
        #         [float(t), float(o), float(p)]
        #         for t, o, p in zip(ts_raw, observed_raw, preds_raw)
        #     ],
        #     columns=["t", "observed", "predicted"],)
        # wandb.log({"forecast_table": prediction_table})



        # matplotlib master panel uploaded as image artifact
        if master_path.exists():
            wandb.log({"runner/master_panel": wandb.Image(str(master_path))})

    wandb.finish()


def end_active_runs() -> None:
    """
    Close any wandb/mlflow runs left active after a failed run_experiment call.

    In a Hydra multirun, jobs execute sequentially in the same process, so a run
    left active by a failed job (init_wandb/init_mlflow ran but log_run_* did not)
    causes the next job's mlflow.start_run() to raise "Run ... is already active".
    """
    if wandb.run is not None:
        wandb.finish()
    if mlflow.active_run() is not None:
        mlflow.end_run()


def init_mlflow(cfg: DictConfig) -> LogCallback:
    """
    Start an MLflow run, log the full Hydra config as params, return a log callback.
    The callback is called every epoch with a metrics dict and a step number.
    """

    # tracking URI points to the local mlflow.db (set in experiments config)
    mlflow.set_tracking_uri(str(cfg.experiments.mlflow.tracking_uri))
    # top-level group = preset; creates the experiment if it doesn't exist
    mlflow.set_experiment(str(getattr(cfg, "preset_name", "default")))
    mlflow.start_run()

    mlflow.set_tags({
        "experiment": str(cfg.experiments.mlflow.experiment_name),
        "model":      str(cfg.architecture.name),
        "data":       str(cfg.data.name),
        "prior":      str(getattr(cfg, "priors", {}).get("name", "none")),
        "training":   str(cfg.training.name),
    })

    # log the full Hydra config as params so every run is reproducible from the MLflow UI
    # MLflow params must be strings; keys capped at 250 chars, values at 500
    # _flatten_dict converts nested dicts like {"model": {"lr": 0.01}} → {"model/lr": "0.01"}
    cfg_dict: Any = OmegaConf.to_container(cfg, resolve=True)
    flat = _flatten_dict(cfg_dict)
    mlflow.log_params({k[:250]: str(v)[:500] for k, v in flat.items()})

    # return a callback that the training loop calls each epoch to log metrics
    # filters out non-numeric values (strings, bools) since MLflow only accepts floats
    def log_callback(metrics: dict, step: int | None = None) -> None:
        numeric = {k: float(v) for k, v in metrics.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if numeric:
            mlflow.log_metrics(numeric, step=step)

    return log_callback


def log_run_mlflow(*,
                   wandb_store: Mapping[str, Any],
                   plots_dir: str | Path,
                   lightweight: bool = False,
                   ) -> None:
    """
    Log post-training summary metrics and plot artifacts to the active MLflow run,
    then close the run.
    """
    plots_dir = Path(plots_dir)
    # log final scalar metrics (forecast RMSE, train RMSE, etc.) to the run summary
    # bools must be explicitly excluded
    scalar_metrics = {
        k: float(v) for k, v in wandb_store.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    if scalar_metrics:
        mlflow.log_metrics(scalar_metrics)

    # upload all plots from  the plotting directory as MLflow artifacts
    # skipped in lightweight mode (sweeps) since we don't need per-run plots
    if not lightweight and plots_dir.exists() and any(plots_dir.iterdir()):
        mlflow.log_artifacts(str(plots_dir), artifact_path="plots")

    mlflow.end_run()
