"""
Functions for logging result on Weights and Biases and MLflow.

wandb and mlflow are imported inside the functions that use them, not at the top: importing
them takes ~1 s together, which every run paid even with tracking switched off.
"""
import sys
from pathlib import Path
from typing import Dict,Any
from collections.abc import Mapping, Callable
from jaxtyping import Array, Float
import jax
import jax.numpy as jnp
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import src.utils.printing_reporting as print_rep

LogCallback = Callable[[dict[str, Any]], None]


class Tee:
    """
    Splits writes across two streams simultaneously.

    Used in main.py to redirect sys.stdout and sys.stderr so that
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

def metric_arrays(model: Any,
                  train_loss: Float[Array, ""],
                  ) -> Dict[str, Array]:
    """
    One epoch's progress metrics as arrays, so they can be computed inside JIT (and, later,
    inside a scan over epochs). metric_columns turns them into history columns.
    (no train/rmse here: sqrt(loss) is only an RMSE for mse; the real training RMSE is
    computed on print epochs in train_runner and saved by post_run_analysis)

    Returns:
        metrics - "train/loss", and when the model has them: "model/z0" (initial state in
                  model units, flattened), "model/<name>" for every trainable kinetic parameter
                  and "model/noise_<name>" for the observation model's scalar parameters
                  (sigma, phi, s)

    Args:
        model      - the model after this epoch's update
        train_loss - this epoch's loss
    """
    metrics: Dict[str, Array] = {
        "train/loss": train_loss,
    }
    # initial state; z0 is a property that applies the constraints, so read it once
    z0 = getattr(model, "z0", None)
    if z0 is not None:
        metrics["model/z0"] = jnp.reshape(z0, -1)

    # only trainable kinetic parameters are logged per epoch -- a fixed value never
    # changes, and is already captured once in the run's saved hydra config.
    if hasattr(model, "prior"):
        params = print_rep.get_kinetic_parameters(model)
        for name, value in params.items():
            if getattr(model.prior, name).trainable:
                metrics[f"model/{name}"] = value

    # observation model's scalar parameters (sigma, phi, s), e.g. model/noise_phi
    noise = getattr(model, "noise", None)
    if noise is not None:
        for name, value in noise.scalar_params().items():
            metrics[f"model/noise_{name}"] = value

    return metrics


def metric_columns(stacked: Mapping[str, Array],
                   first_epoch: int,
                   ) -> Dict[str, list[float]]:
    """
    History columns from metric_arrays, with one device-to-host transfer for the whole block.

    Returns:
        columns - key -> one float per epoch: "train/loss", "train/epoch",
                  "model/z0" (one compartment) or "model/z0_<i>" (one column per compartment),
                  "model/<name>", "model/noise_<name>"

    Args:
        stacked     - metric_arrays of one epoch, or of a block of epochs stacked along a
                      leading axis (e.g. the output of a scan over epochs)
        first_epoch - global epoch number of the block's first epoch
    """
    host = {k: np.asarray(v) for k, v in jax.device_get(dict(stacked)).items()}
    # a single epoch has a scalar loss, a block has one loss per epoch
    n = int(np.atleast_1d(host["train/loss"]).shape[0])

    columns: Dict[str, list[float]] = {
        "train/loss":  host["train/loss"].reshape(n).tolist(),
        "train/epoch": [float(first_epoch + i) for i in range(n)],
    }
    if "model/z0" in host:
        z0 = host["model/z0"].reshape(n, -1)
        if z0.shape[1] == 1:
            columns["model/z0"] = z0[:, 0].tolist()
        else:
            for i in range(z0.shape[1]):
                columns[f"model/z0_{i}"] = z0[:, i].tolist()
    for key, values in host.items():
        if key not in columns and key != "model/z0":
            columns[key] = values.reshape(n).tolist()
    return columns


def init_wandb(cfg: DictConfig) -> LogCallback:
    """
    Initialises a Weights and Biases run.
    """
    import wandb  # pylint: disable=import-outside-toplevel  # only when W&B is enabled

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
                ) -> None:
    """
    Log post-run analysis to W&B.

    Logs scalar summaries to wandb.summary (comparable across runs in tables/sweeps), plus:
      - traj/* step metrics (traj/obs, traj/pred, traj/resid vs traj/t) — overlayable across runs
      - forecast line_series chart — single-run overlay of predicted vs observed
      - master_panel image if it exists on disk
    """
    import wandb  # pylint: disable=import-outside-toplevel  # only when W&B is enabled

    plots_dir = Path(plots_dir)
    model_name = str(cfg.architecture.name).lower().replace(" ", "_")
    master_path = plots_dir / f"master_panel_{model_name}.png"

    # scalar summaries → wandb.summary (visible in run tables and sweep comparisons)
    for k, v in wandb_store.items():
        if np.isscalar(v) or (isinstance(v, (int, float, str))):
            wandb.summary[k] = v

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

    A package that was never imported can't have an active run, so this looks it up in
    sys.modules instead of importing it (which would cost the import time on every run).
    """
    # a package that was never imported can't have an active run, so look it up in
    # sys.modules instead of importing it (importing would cost the import time on every run)
    wandb = sys.modules.get("wandb")
    if wandb is not None and wandb.run is not None:
        wandb.finish()
    mlflow = sys.modules.get("mlflow")
    if mlflow is not None and mlflow.active_run() is not None:
        mlflow.end_run()


def init_mlflow(cfg: DictConfig) -> LogCallback:
    """
    Start an MLflow run, log the full Hydra config as params, return a log callback.
    The callback is called every epoch with a metrics dict and a step number.
    """
    import mlflow  # pylint: disable=import-outside-toplevel  # only when MLflow is enabled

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
                   ) -> None:
    """
    Log post-training summary metrics and plot artifacts to the active MLflow run,
    then close the run.
    """
    import mlflow  # pylint: disable=import-outside-toplevel  # only when MLflow is enabled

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
    if plots_dir.exists() and any(plots_dir.iterdir()):
        mlflow.log_artifacts(str(plots_dir), artifact_path="plots")

    mlflow.end_run()
