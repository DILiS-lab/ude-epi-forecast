"""
Utility functions for printing and reporting to terminal
"""
from typing import Any, cast
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
import math
import time
import traceback
import numpy as np
import jax
from jaxtyping import Array
import equinox as eqx
from omegaconf import DictConfig, OmegaConf
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import ValueType
# local
from src.data.data_structures import SeriesData
from src.data.data_structures import ExpData
from src.models.base_ode import BaseODE


def printing_multirun_header(cfg: DictConfig, out_dir: Path) -> None:
    """
    Prints basic info
    - number of runs
    - what's being swept over
    - make a box of what configs aren't in the sweep
    ------- Fixed ---------
    Data

    Called once from the aggregation callback's on_multirun_start, before any job runs.

    Returns:
        None - prints to the terminal only

    Args:
        cfg - the multirun config the callback receives (with its hydra section)
        out_dir - the aggregate folder the callback made, printed so it can be found
            when quiet mode keeps each job's output out of the terminal
    """
    #----------------------------------------------------#
    # Header for chosen run
    #----------------------------------------------------#

    sweep_dict = sweep_values(cfg)   # if in sweep_dict -> swept
    # Optuna runs n_trials, whatever it searches; the basic sweeper runs every combination
    n_trials = cfg.hydra.sweeper.get("n_trials")
    num_runs = int(n_trials) if n_trials else math.prod(len(v) for v in sweep_dict.values())
    choices = cfg.hydra.runtime.choices # all choices

    preset = str(cfg.preset_name)

    # (label shown, sweep key that would change this row, value in the base config)
    # if its a config group you need choices[]
    candidates = [
        ("model",    "architecture",     str(cfg.architecture.name)),
        # .get: some presets have no prior (e.g. testing, a pure MLP)
        ("prior",    "priors",           choices.get("priors") or "none"),
        ("data",     "data",             str(cfg.data.name)),
        ("training", "training",         str(cfg.training.name)),
        ("ode_init", "ode_init",         choices.get("ode_init") or "none"),
        ("seed",     "experiments.seed", str(cfg.experiments.seed)),
        ("launcher", "launchers",        choices["launchers"]),
    ]
    # a row is fixed when its sweep key is not swept
    List_fixed = [(label, value) for label, sweep_key, value in candidates
                  if sweep_key not in sweep_dict]
    List_fixed.append(("preset", preset))

    # Experiment tracking
    wandb_on  = bool(getattr(getattr(cfg.experiments, "wandb",  None), "enabled", False))
    mlflow_on = bool(getattr(getattr(cfg.experiments, "mlflow", None), "enabled", False))

    # every swept value on one line, with the count; a long sweep wraps in the terminal
    swept_rows = [(key, ", ".join(values) + ("  (range, Optuna picks)" if n_trials
                                             else f"  ({len(values)} values)"))
                  for key, values in sweep_dict.items()]

    # box width from the fixed rows, so a long sweep doesn't stretch the dividers;
    # labels from both sections so the colons line up
    label_w = max(len(k) for k, _ in swept_rows + List_fixed)
    col_w   = max(len(v) for _, v in List_fixed)
    sep = "-" * (label_w + col_w + 5)

    print()
    print()
    print(f"Multirun  ·  {num_runs} runs")
    print(f"Sweep started at {datetime.now().strftime('%H.%M on %d.%m.%Y')}")
    print(sep)
    print(" Swept")
    for key, val in swept_rows:
        print(f"  {key:<{label_w}} : {val}")
    print(sep)
    print(" Fixed")
    for key, val in List_fixed:
        print(f"  {key:<{label_w}} : {val}")
    print(sep)
    print(" Experiment tracking")
    print(f"  {'✓' if wandb_on  else '✗'} Weights & Biases logging")
    print(f"  {'✓' if mlflow_on else '✗'} MLflow logging")
    print(sep)
    print(f"  folder : {out_dir}")
    print()


# known errors -> the short reason shown in the end box;
# the full traceback stays in the run's fail_traceback.log
SHORT_ERRORS = {
    "maximum number of solver steps": "max_steps reached",
}


def short_error(error: str) -> str:
    """
    One-line reason for a failed run, for the end box of a multirun.

    Returns:
        reason - the short name from SHORT_ERRORS if the error contains one of its
            patterns, else the error's first line ("" for no error)

    Args:
        error - the error message saved in the run's run_info.json

    Example:
        short_error("...EquinoxRuntimeError: The maximum number of solver steps was reached...")
            -> "max_steps reached"
        short_error("ValueError: boom")  -> "ValueError: boom"
    """
    for pattern, short in SHORT_ERRORS.items():
        if pattern in error:
            return short
    return error.splitlines()[0] if error else ""


def print_multirun_end(result: Any, t_start: float | None = None) -> None:
    """
    Closing box of a multirun, matching printing_multirun_header: when it finished, how many
    runs completed, which did not (with their error), where the results are.
    Each fact once; the aggregation itself prints nothing.

    Returns:
        None - prints only

    Args:
        result - the AggregateResult from aggregate_multirun / horizon_aggregator
            (uses result.status and result.out_dir)
        t_start - time.time() when the sweep started (the callback's self.t_start);
            None when aggregating by hand later, then the title says "Aggregated at"
    """
    now = datetime.now().strftime("%H.%M on %d.%m.%Y")
    if t_start is None:
        title = f" Aggregated at {now}"
    else:
        title = f" Sweep finished at {now} (took {(time.time() - t_start) / 60:.1f} min)"

    status = result.status
    counts = status["status"].value_counts()
    counts_text = ", ".join(f"{n} {name}" for name, n in counts.items())

    rows = [("runs", f"{len(status)}  ({counts_text})")]

    # every run that did not complete, by number, with a one-line reason: never silently dropped
    not_completed = status[status["status"] != "completed"]
    for i, (_, row) in enumerate(not_completed.iterrows()):
        error = row["error"] if isinstance(row["error"], str) else ""
        reason = short_error(error)
        label = "not done" if i == 0 else ""
        line = f"run {row['run_num']} {row['status']}"
        rows.append((label, f"{line}: {reason}" if reason else line))

    rows.append(("results", str(result.out_dir)))

    # box as wide as the title; long values (errors, paths) just wrap in the terminal
    label_w = max(len(label) for label, _ in rows)
    sep = "-" * (len(title) + 2)
    print()
    print(sep)
    print(title)
    print(sep)
    for label, value in rows:
        print(f"  {label:<{label_w}} : {value}" if label else f"  {'':<{label_w}}   {value}")
    print(sep)
    print()


def get_kinetic_parameter_names(model: BaseODE)->list[str]:
    """
    pulls names from prior
    property in mechanical base class
    """
    if hasattr(model, "prior") and hasattr(model.prior, "kinetic_parameter_names"):
        return list(model.prior.kinetic_parameter_names)
    return []

def get_kinetic_parameters(model: BaseODE) -> dict[str, Any]:
    """
    pull kinetric parameters from prior
    """
    if hasattr(model, "prior") and hasattr(model.prior, "kinetic_parameters"):
        return model.prior.kinetic_parameters
    return {}


def loss_label(loss_cfg: Any, short: bool = False) -> str:
    """
    Readable name of the training loss from its config entry.

    Returns:
        label - the registry key for a plain loss (e.g. "mse");
                for a CombinedLoss "fn×weight + fn×weight", or "combined" if short;
                otherwise the class name from _target_

    Args:
        loss_cfg - cfg.training.loss: a string, or a config with _target_ (and terms)
        short    - True gives a label that fits a printout column
    """
    if isinstance(loss_cfg, str):
        return loss_cfg
    if hasattr(loss_cfg, "terms"):
        if short:
            return "combined"
        return " + ".join(f"{t['fn']}×{t['weight']}" for t in loss_cfg.terms)
    target = str(getattr(loss_cfg, "_target_", "custom"))
    return target.rsplit(".", maxsplit=1)[-1]


def _trainable_kinetic_names(model: Any) -> list[str]:
    """
    Names of the trainable kinetic parameters: only these vary from epoch to epoch (a fixed
    one would repeat the same number down every row), and only these are in the history.
    """
    if not hasattr(model, "prior"):
        return []
    return [n for n in get_kinetic_parameter_names(model) if getattr(model.prior, n).trainable]


def _table_header(model: Any, loss_name: str) -> list[str]:
    """
    Header and separator of the training table: epoch, loss, the trainable kinetic
    parameters, z0 per compartment in data units

    Returns:
        lines - [header, separator]

    Args:
        model     - the trained model (for the parameter and compartment names)
        loss_name - this phase's loss, e.g. "mse", "obs_nll"
    """
    columns = ["Epoch", loss_name.upper()]
    widths = [6, 13]
    for name in _trainable_kinetic_names(model):
        columns.append(name)
        widths.append(10)
    # initial condition per compartment, data units (people): z0 is trainable too
    for name in _z0_column_names(model):
        columns.append(name)
        widths.append(11)
    header = " | ".join(f"{name:>{w}}" for name, w in zip(columns, widths))
    separator = "-|-".join("-" * w for w in widths)
    return [header, separator]


def _table_row(model: Any,
               history: Mapping[str, Any],
               i: int,
               loss_name: str,
               z0_data: np.ndarray | None) -> str:
    """
    One row of the training table, from row i of the history; columns as _table_header

    Args:
        model     - the trained model (for the parameter names)
        history   - training history, one entry per epoch
        i         - index of the epoch in the history
        loss_name - this phase's loss
        z0_data   - z0 in data units at this epoch (None: no z0 columns)
    """
    loss = float(history["train/loss"][i])
    values = [f"{int(history['train/epoch'][i]):6d}", f"{loss:13.3e}"]
    for name in _trainable_kinetic_names(model):
        values.append(f"{float(history[f'model/{name}'][i]):10.5f}")
    if z0_data is not None:
        for value in z0_data:
            values.append(f"{float(value):11.4g}")
    return " | ".join(values)


def _z0_data_units(model: Any, history: Mapping[str, Any], i: int) -> np.ndarray | None:
    """
    z0 at row i of the history, in data units (e.g. people)

    The history stores model.z0 in model units. This undoes the scaling, as
    get_initial_cond_data_units does for the live model.

    Returns:
        z0_data - shape (D,), or None if the model has no z0 columns
    """
    if not _z0_column_names(model):
        return None
    if "model/z0" in history:
        z0 = np.asarray([history["model/z0"][i]])
    else:
        n = len(model.prior.state_names)
        z0 = np.asarray([history[f"model/z0_{k}"][i] for k in range(n)])
    return np.atleast_1d(np.asarray(model.target_scaler.inverse_transform(z0)))


def write_run_report(path: Path,
                     *,
                     cfg: DictConfig,
                     model: Any,
                     history: Mapping[str, Any],
                     train_seconds: float) -> bool:
    """
    The training table, written after training from the history (training runs every
    stage as one scan, so there is no table to print while it runs).

    One row every training.print_every epochs, with the columns the live table had: epoch,
    loss, trainable kinetic parameters, z0 per compartment in data units.
    A run with a warm-up (training.warmup) gets one table per phase, each under its own loss.
    The elapsed time is given once, for the whole training, instead of per row.

    Returns:
        written - False when training.print_every is off or not below num_epochs (the live
                  table didn't print then either), so no file is written

    Args:
        path          - where to write, e.g. run_dir / "run_report.txt"
        cfg           - the run's config (training.print_every, num_epochs, loss, warmup)
        model         - the trained model (parameter and compartment names, scaler)
        history       - the training history (one entry per epoch)
        train_seconds - wall time of the training, compile included
    """
    train_cfg = cfg.training
    print_every = int(train_cfg.print_every or 0)
    num_epochs = int(train_cfg.num_epochs)
    if not 0 < print_every < num_epochs:
        return False

    # (first epoch, end epoch, loss, label) of each phase
    warmup = OmegaConf.select(cfg, "training.warmup", default=None)
    loss = loss_label(train_cfg.loss, short=True)
    if warmup is None:
        phases = [(0, num_epochs, loss, "")]
    else:
        n_warm = int(warmup.epochs)
        phases = [(0, n_warm, str(warmup.loss), "Phase 1 of 2, warm-up"),
                  (n_warm, num_epochs, loss, "Phase 2 of 2")]

    epochs = [int(e) for e in history["train/epoch"]]
    # a model without an ODE (a baseline) has no prediction map
    predictor = getattr(model, "predictor", None)
    predictor_name = "none" if predictor is None else type(predictor).__name__
    lines = [
        f"Training report  ·  {cfg.get('preset_name', '')}  ·  {cfg.architecture.name}",
        f"Training took {train_seconds:.2f} s (compile included)",
        f"Loss: {loss_label(train_cfg.loss)}  |  prediction map: {predictor_name}",
        f"One row every {print_every} epochs (training.print_every); z0 in data units",
        "",
    ]
    for first, end, loss_name, label in phases:
        if label:
            lines.append(f"{label}: {loss_name}, epochs {first} to {end - 1}")
        lines += _table_header(model, loss_name)
        for i, epoch in enumerate(epochs):
            if first <= epoch < end and epoch % print_every == 0:
                lines.append(_table_row(model, history, i, loss_name,
                                        _z0_data_units(model, history, i)))
        lines.append("")

    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return True


def _z0_column_names(model: Any) -> list[str]:
    """
    Column names for the z0 of each compartment in the training table

    Returns:
        names - e.g. ["S0", "E0", "I0", "R0"] from prior.state_names,
                [] if the model has no prior (MlpNode) or no z0
    """
    if hasattr(model, "prior") and hasattr(model, "z0"):
        return [f"{name}0" for name in model.prior.state_names]
    return []


def get_initial_cond(model: Any) -> tuple[str, np.ndarray] | tuple[None, None]:
    if hasattr(model, "z0"):
        return "z0", np.asarray(model.z0)
    return None, None


def get_initial_latent_state(model: Any) -> np.ndarray | None:
    if hasattr(model, "z0"):
        return np.asarray(model.z0)
    return None


def get_initial_cond_data_units(model: Any) -> np.ndarray | None:
    """
    z0 mapped back to data units (e.g. people).
    model.z0 is in model units, which under y_scaler=max are divided by max_val.
    """
    if not hasattr(model, "z0"):
        return None
    # z0 works for both z0 paths (old z0_free + constraint, new z0 config block)
    return np.asarray(model.target_scaler.inverse_transform(model.z0))


def print_initial_condition(model: Any, title: str) -> None:
    """
    Prints z0 under a title, in model units and in data units.
    Data units are the ones to compare across scalers.
    """
    init_name, init_obj = get_initial_cond(model)
    if init_obj is None:
        return

    print(title)
    print("-" * 30)
    print(f"{init_name} (model units) = {np.array2string(init_obj, precision=4)}")

    z0_data = get_initial_cond_data_units(model)
    if z0_data is not None:
        state_names = getattr(getattr(model, "prior", None), "state_names", None)
        if state_names is not None and len(state_names) == len(z0_data):
            labelled = ", ".join(f"{n}0 = {v:.4g}" for n, v in zip(state_names, z0_data))
            print(f"{init_name} (data units)  = {labelled}")
        else:
            print(f"{init_name} (data units)  = {np.array2string(z0_data, precision=4)}")
    print()












def print_initial_diags(cfg: DictConfig,
                        model: Any,
                        model_input: SeriesData,
                        exp_data: ExpData,
                        )->None:
    """
    Basic testing and reporting to terminal before training: run header, initial
    condition, initial kinetic parameters (value, trainable, how the start was set:
    drawn from start_dist or fixed from the config), trainable parameter counts and a
    first solve.
    Args:
        cfg         - full run config
        model       - the built model
        model_input - training data passed to the first solve
        exp_data    - experiment data (windows, scalings) for the header
    """


    #----------------------------------------------------#
    # Header for chosen run
    #----------------------------------------------------#

    data_name = str(cfg.data.name)
    model_name = str(cfg.architecture.name)
    training_name = str(cfg.training.name)
    preset = str(getattr(cfg, "preset_name","None"))
    try:
        from hydra.core.hydra_config import HydraConfig
        _hcfg      = HydraConfig.get()
        prior_name   = _hcfg.runtime.choices.get("priors", "")
        launcher_name = _hcfg.runtime.choices.get("launchers", "local")
        nn_name       = _hcfg.runtime.choices.get("nn", "")
    except Exception:  # pylint: disable=broad-except
        prior_name    = ""
        launcher_name = "local"
        nn_name       = ""
    # observation model (configs/noise/): the built object knows its family, also without Hydra
    noise = getattr(model, "noise", None)
    noise_name = noise.family if noise is not None else "none (point prediction)"
    wandb_on  = bool(getattr(getattr(cfg.experiments, "wandb",  None), "enabled", False))
    mlflow_on = bool(getattr(getattr(cfg.experiments, "mlflow", None), "enabled", False))
    from datetime import date
    rows = [
        ("model",    model_name),
        ("nn",       nn_name),
        ("noise",    noise_name),
        # only models with a mechanistic prior (UDE, pure prior); a preset still selects a
        # prior group for the pure NN models (mlp), which never use it
        *([("prior", prior_name)] if getattr(model, "prior", None) is not None else []),
        ("data",     data_name),
        ("training", training_name),
        ("launcher", launcher_name),
        ("preset",   preset),
        ("date",     date.today().strftime("%d-%m-%Y")),
    ]
    col_w  = max(len(v) for _, v in rows)
    label_w = max(len(k) for k, _ in rows)
    sep = "-" * (label_w + col_w + 5)
    print()
    print()
    print("Running")
    print(sep)
    for key, val in rows:
        print(f"  {key:<{label_w}} : {val}")
    print(sep)
    print(f"  {'✓' if wandb_on  else '✗'} Weights & Biases logging")
    print(f"  {'✓' if mlflow_on else '✗'} MLflow logging")
    print(sep)
    print()

    # helper functions
    def arr(x: Any) -> str:
        return np.array2string(np.asarray(x), precision=4)

    def norm(x: Any) -> float:
        return float(np.linalg.norm(np.asarray(x)))

    # f string formatting
    fmt = ".4e"


    #----------------------------------------------------#
    # Data analysis
    #----------------------------------------------------#

    y_scaled = model_input.y
    ts_scaled = model_input.ts

    y_raw = exp_data.raw.y_raw
    ts_raw = exp_data.raw.ts_raw

    print()
    print("Data dimensions")
    print("-" * 30)
    print(f"ts_raw[:5] = {arr(ts_raw[:5])}")
    print(f"ts_scaled[:5] = {arr(ts_scaled[:5])}")
    print(f"observed_raw[:5] = {arr(y_raw[:5])}")
    print(f"observed_scaled[:5] = {arr(y_scaled[:5])}")
    print(f"scaler   = {type(exp_data.target_scaler).__name__}")
    if hasattr(exp_data.target_scaler, "max_val"):
        print(f"y_scale (max_val) = {float(exp_data.target_scaler.max_val)}")
    print(f"t_scale = {float(exp_data.t_scale)}")
    print("-" * 30)
    print()

    #----------------------------------------------------#
    # Inititial condition
    # e.g. y0 for NODE or z0 for NCDE
    #----------------------------------------------------#
    print()
    print_initial_condition(model, "Initial guess for initial condition")

    print("Initial parameter values")
    print("-" * 30)

    #----------------------------------------------------#
    # Prior kinetic parameters
    #----------------------------------------------------#
    if hasattr(model, "prior"):
        params = get_kinetic_parameters(model)
        t_scale = float(getattr(model, "t_scale", 1.0))
        col_w = 12   # width of the "Value (/day)" header, so the values line up under it
        # Kinetic parameters are used directly (per-day rates) in base_flows; t_scale only
        # rescales the solver's time axis, not parameter meaning -- there is no separate
        # "scaled" value to report.
        header = f"{'Parameter':<12} {'Value (/day)':>{col_w}}  {'Trainable':<9}  Start"
        print(header)
        print("-" * len(header))
        for name, value in params.items():
            v = float(value)
            kp = getattr(model.prior, name, None)
            trainable = "yes" if getattr(kp, "trainable", False) else "no"
            # how the start was set: drawn from start_dist, or the config value
            start = repr(kp.start_dist) if getattr(kp, "random_init", False) else "fixed"
            print(f"{name:<12} {v:{col_w}.5f}  {trainable:<9}  {start}")
        if "beta" in params and "gamma" in params and float(params["gamma"]) > 0:
            r0 = float(params["beta"]) / float(params["gamma"])
            print(f"{'R0':<12} {r0:{col_w}.3f}   (dimensionless)")
        # observation-side trainables, e.g. PredictShedding's shedding rate
        predictor = getattr(model, "predictor", None)
        if predictor is not None and hasattr(predictor, "rho"):
            print(f"{'rho':<12} {float(predictor.rho):{col_w}.5f}   (data units per person)")
        print(f"t_scale = {t_scale:.1f} days")

    if hasattr(model, "N"):
        print(f"model.N = {float(model.N):{fmt}}")


    #----------------------------------------------------#
    # Alpha : NN-Prior coupling parameters
    #----------------------------------------------------#
    if hasattr(model, "alpha_nn"):
        print(f"alpha_nn    = {float(model.alpha_nn):.4f}")
    if hasattr(model, "alpha_prior"):
        print(f"alpha_prior = {float(model.alpha_prior):.4f}")
    if hasattr(model, "alpha"):
        alpha = np.asarray(model.alpha)
        print(f"alpha = {alpha}")


    #----------------------------------------------------#
    # Trainable parameter counting
    #----------------------------------------------------#
    n_params = count_parameters(model)
    print()
    print("Trainable parameters")
    print("-" * 30)
    print(f"Model has {n_params} trainable parameters")
    if hasattr(model, "nn_raw"):
        n_params_nn = count_parameters(model.nn_raw)
        print(f"Neural network has {n_params_nn:,} trainable parameters")
    if hasattr(model, "prior"):
         n_params_prior = count_parameters(model.prior)
         print(f"Prior has {n_params_prior} trainable parameters")

    print("-" * 30)
    print()
    print()


    #----------------------------------------------------#
    # Model initial solution
    #----------------------------------------------------#

    print("Model initial solution")
    print("-" * 30)
    try:
        pred0 = model(model_input=model_input)
        print("✓ Initial solve + pred succeeded")
        print()

    except Exception:
        print("✗ Initial solve failed:")
        traceback.print_exc()


    #----------------------------------------------------#
    # Vector field quantities
    #----------------------------------------------------#
    # getattr for "get object"
    prior_fn = getattr(model, "prior_term", None)
    nn_fn = getattr(model, "nn_term", None)
    prior0 = None
    nn0 = None
    prior_contrib0 = None
    nn_contrib0 = None
    t0 = float(ts_scaled[0]) # note scaled time
    init_latent_state = np.asarray(get_initial_latent_state(model))
    if callable(prior_fn) and init_latent_state is not None:
        prior0 = cast(Array, prior_fn(t0, init_latent_state, None))
        alpha_prior = getattr(model, "alpha_prior", None)


        if alpha_prior is not None:
            alpha_prior_f = float(alpha_prior)
            prior_contrib0 = alpha_prior_f * prior0
            print(f"alpha_prior * prior = {arr(prior_contrib0)}")
        else:
            print(f"prior = {arr(prior0)}")

    if callable(nn_fn) and init_latent_state is not None:
        nn0 = cast(Array, nn_fn(t0, init_latent_state, None))
        alpha_nn = getattr(model, "alpha_nn", None)
        if alpha_nn is not None:
            alpha_nn_f = float(alpha_nn)
            nn_contrib0 = alpha_nn_f * nn0
            print(f"alpha_nn * nn = {arr(nn_contrib0)}")
        else:
            print(f"nn = {arr(nn0)}")


    #----------------------------------------------------#
    # Norms at training time  = 0
    #----------------------------------------------------#
    print()
    if prior0 is not None:
        print(f"||prior0|| = {norm(prior0):{fmt}}")
    if nn0 is not None:
        print(f"||nn0|| = {norm(nn0):{fmt}}")
    if prior_contrib0 is not None:
        print(f"||alpha_prior * prior0|| = {norm(prior_contrib0):{fmt}}")
    if nn_contrib0 is not None:
        print(f"||alpha_nn * nn0|| = {norm(nn_contrib0):{fmt}}")
    if (
    prior_contrib0 is not None and nn_contrib0 is not None
    and hasattr(model, "alpha_prior") and float(model.alpha_prior) > 0.0):
        ratio0 = norm(nn_contrib0) / (norm(prior_contrib0) + 1e-12)
        print(f"||nn/prior|| = ratio0 = {ratio0:{fmt}}")

    print()
    return







def print_final_diags(model: Any,
                      analysis: Mapping[str, Any],
                     )->None:
    """
    Print final results
    """
    print()
    print("Final trained model")
    print("-" * 30)
    print()
    print_initial_condition(model, "Final values for initial condition")

    print("Final parameter values")
    print("-" * 30)

    if hasattr(model, "prior"):
        params = get_kinetic_parameters(model)
        t_scale = float(getattr(model, "t_scale", 1.0))
        col_w = 12   # width of the "Value (/day)" header, so the values line up under it
        # Kinetic parameters are used directly (per-day rates) in base_flows; t_scale only
        # rescales the solver's time axis, not parameter meaning -- there is no separate
        # "scaled" value to report.
        header = f"{'Parameter':<12} {'Value (/day)':>{col_w}}"
        print(header)
        print("-" * len(header))
        for name, value in params.items():
            v = float(value)
            print(f"{name:<12} {v:{col_w}.5f}")
        if "beta" in params and "gamma" in params and float(params["gamma"]) > 0:
            r0 = float(params["beta"]) / float(params["gamma"])
            print(f"{'R0':<12} {r0:{col_w}.3f}   (dimensionless)")
        # observation-side trainables, e.g. PredictShedding's shedding rate
        predictor = getattr(model, "predictor", None)
        if predictor is not None and hasattr(predictor, "rho"):
            print(f"{'rho':<12} {float(predictor.rho):{col_w}.5f}   (data units per person)")
        print(f"t_scale = {t_scale:.1f} days")

    print()



    label = analysis["col"].replace("_", " ")


    def _scalar_lines(prefix: str) -> list[str]:
        metric_order = ["mse", "mae", "rmse", "rel_rmse"]
        lines = []
        for name in metric_order:
            val = analysis.get(f"{prefix}/{name}", float("nan"))
            val = float(val)
            if name == "mse":
                lines.append(f"{name:<10} = {val:.3e} [({label})^2]")
            elif "rel" in name:
                lines.append(f"{name:<10} = {val:.3e}")
            else:
                lines.append(f"{name:<10} = {val:.3e} [{label}]")
        return lines

    def _two_col_block(title: str, left_lines: list[str], right_lines: list[str]) -> None:
        col = 42
        sep = "-" * (col * 2 + 3)
        print(title)
        print(sep)
        print(f"  {'On training':<{col}}  On forecast")
        print(sep)
        for l, r in zip(left_lines, right_lines):
            print(f"  {l:<{col}}  {r}")
        print(sep)
        print()


    #----------------------------------------------------#
    #  Scalar error metrics — training vs forecast
    #----------------------------------------------------#
    tr_scalar = _scalar_lines("train")
    fc_scalar = _scalar_lines("forecast")
    if any(not np.isnan(float(analysis.get(f"forecast/{m}", float("nan"))))
           for m in ["mse", "mae", "rmse"]):
        _two_col_block("Scalar error metrics", tr_scalar, fc_scalar)

    print()
    return



def count_parameters(model: eqx.Module) -> int:
    """
    Counts the number of trainable parameters (leaves)
    """
    leaves = eqx.filter(model, eqx.is_array)
    return sum(x.size for x in jax.tree_util.tree_leaves(leaves))


def count_params_per_obj(model: eqx.Module, attr:str) -> int:
    """
    count sub parts e.g. count_params_per_obj(model, "prior")
    """
    sub = getattr(model, attr)
    if not hasattr(model, attr):
        return 0
    return count_parameters(sub)


def sweep_values(cfg: DictConfig) -> dict[str, list[str]]:
    """
    What this multirun sweeps over, read the same way Hydra's basic sweeper reads it.
    made a checking script for it - scripts/check_sweep_vals.py

    uv run python scripts/check_sweep_vals.py prior_sweep_incidence

    prior_sweep_incidence
    priors (6): ['sis', 'sir', 'sirs', 'seis', 'seir', 'seirs']
    data.time.time_scaling (2): ['max', 'none']
    runs: 12


    Returns:
        swept - {key: [values]} for every swept key, e.g. {"priors": ["si", "sis", "sir"]}.
            The number of runs is the product of the list lengths. A sweep with no fixed list
            of values (Optuna's interval(a, b)) gives its range as the one entry, e.g.
            {"training.l2_weight": ["tag(log, interval(1e-5, 1e-1))"]}; Optuna picks the values.

    Args:
        cfg - the multirun config the callback receives (with its hydra section)
    """
    # sweeps written in the preset, under hydra.sweeper.params, e.g. priors: si,sis,sir
    params = [f"{key}={value}" for key, value in (cfg.hydra.sweeper.params or {}).items()]
    # overrides typed on the command line, e.g. training.seed=1,2
    task = list(cfg.hydra.overrides.task)

    swept = {}
    for override in OverridesParser.create().parse_overrides(params + task):
        if override.value_type == ValueType.INTERVAL_SWEEP:
            # a range, not a list: can't be enumerated (Hydra raises), keep its text
            swept[override.key_or_group] = [override.input_line.split("=", 1)[1]]
        elif override.is_sweep_override():
            swept[override.key_or_group] = list(override.sweep_string_iterator())
        else:
            # a single value given later replaces an earlier sweep of the same key, as in
            # Hydra's basic sweeper (e.g. a preset sweeps priors, the command line says priors=sir)
            swept.pop(override.key_or_group, None)
    return swept