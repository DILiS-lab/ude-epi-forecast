"""
Orchestrator for training.

train_orchestrator
    -> builds loss_fn, optimizer, opt_state
    -> calls training_runner(...)

training_runner
    -> runs stage and epoch loops
    -> calls train_step

Optional two-phase training, with an observation model (noise=...) and obs_nll in training.loss:

    training:
      warmup:
        epochs: 2500          # phase 1: fit the mean only, with `loss`; part of num_epochs
        loss: mse             # any mean-only loss from the registry (mse, log_mse, ...)
        noise_init: residuals # at the switch: residuals (fit the noise parameters to the
                              # warm-up's residuals) or config (keep their config init)

Phase 2 trains everything with training.loss for the remaining num_epochs - epochs. At the switch
the optimizer state is reset, which also restarts the learning-rate schedules. During phase 1 the
noise parameters get no gradient, so Adam leaves them unchanged. Epochs count on across the
phases; train/loss switches from the warm-up loss to training.loss at epoch `epochs`.
"""
# Responsibilities:
# - takes training factory outputs to runtime data
# - execute the training loop and finalize training
from __future__ import annotations
import time
from typing import Optional, Any
from omegaconf import DictConfig, OmegaConf
import hydra
import equinox as eqx
# local imports
from src.training.optimizers import build_optimizer, describe_optimizer
from src.training.train_runner import training_runner
from src.training.loss_functions import loss_factory, uses_obs_nll
from src.data.data_structures import SeriesData


def train_orchestrator(
    cfg: DictConfig,
    model_input: SeriesData,
    model: eqx.Module,
    *,
    log_callback=None,
    checkpoint_callback = None,
    args: Optional[Any]= None,
    ):
    """
    Orchestrator: uses factory outputs and executes the training loop.
    """
    # string → registry lookup; DictConfig with _target_ → hydra instantiate (e.g. CombinedLoss)
    loss_cfg = cfg.training.loss
    if isinstance(loss_cfg, str):
        loss_fn = loss_factory(loss_cfg)
    else:
        loss_fn = hydra.utils.instantiate(loss_cfg)
    # an observation model only trains through obs_nll; with any other loss its parameters
    # would get no gradient and silently stay at their starting values
    if getattr(model, "noise", None) is not None and not uses_obs_nll(loss_cfg):
        raise ValueError(f"an observation model (noise={model.noise.family}) needs obs_nll "
                         f"in training.loss (alone or as a CombinedLoss term), got {loss_cfg}")
    # one optimizer, or one per parameter group with training.param_groups (src/training/optimizers.py)
    optimizer = build_optimizer(cfg.training)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    if OmegaConf.select(cfg, "training.param_groups", default=None):
        print("Optimizer per parameter group:")
        print(describe_optimizer(cfg.training))

    start_time = time.time()

    warmup = OmegaConf.select(cfg, "training.warmup", default=None)
    if warmup is None:
        model, history = training_runner(
            model=model,
            model_input=model_input,
            cfg=cfg,
            opt_state=opt_state,
            optimizer=optimizer,
            loss_fn=loss_fn,
            log_callback=log_callback,
            checkpoint_callback = checkpoint_callback,
            args=args,
        )
    else:
        model, history = _train_with_warmup(
            cfg, warmup, model, model_input, optimizer, opt_state, loss_fn,
            log_callback=log_callback, checkpoint_callback=checkpoint_callback, args=args)

    # finalize training
    tot_time = time.time() - start_time
    print()
    print(f"Training finished in {tot_time:.2f}s  [{cfg.training.name}]")
    loss_history = history.get("train/loss", []) if history is not None else []
    if loss_history:
        loss_name = str(cfg.training.loss) if isinstance(cfg.training.loss, str) else type(loss_fn).__name__
        print(f"Final training loss: {float(loss_history[-1]):.5f} ({loss_name})")

    print()
    return model, history


def _train_with_warmup(cfg, warmup, model, model_input, optimizer, opt_state, loss_fn, *,
                       log_callback, checkpoint_callback, args):
    """
    Two phases: the mean only with warmup.loss, then everything with training.loss
    (see module docstring).

    Returns:
        model   - the trained model
        history - as training_runner, concatenated over the phases, plus train/warmup_epochs

    Args:
        cfg                 - full config
        warmup              - the training.warmup block (epochs, loss, noise_init)
        model               - model with an observation model (model.noise)
        model_input         - training data
        optimizer           - built optimizer; its state is reset at the switch
        opt_state           - optimizer state for phase 1
        loss_fn             - the phase-2 loss, built from training.loss (contains obs_nll)
        log_callback        - passed to training_runner
        checkpoint_callback - passed to training_runner
        args                - optional extra model inputs, passed to training_runner

    Raises:
        ValueError - no observation model, epochs outside (0, num_epochs), an obs_nll warm-up
                     loss, or an unknown noise_init
    """
    num_epochs = int(cfg.training.num_epochs)
    n_warm = int(warmup.epochs)
    warm_loss = str(warmup.loss)
    noise_init = str(warmup.get("noise_init", "residuals"))
    # train_orchestrator has already checked that training.loss contains obs_nll when
    # there is an observation model
    if getattr(model, "noise", None) is None:
        raise ValueError("training.warmup needs an observation model (noise=...)")
    if not 0 < n_warm < num_epochs:
        raise ValueError(f"training.warmup.epochs={n_warm} must be in (0, num_epochs={num_epochs})")
    if warm_loss.lower() == "obs_nll":
        raise ValueError("training.warmup.loss must fit the mean only, not obs_nll")
    if noise_init not in ("residuals", "config"):
        raise ValueError(f"training.warmup.noise_init: residuals or config, got {noise_init}")

    print(f"Warm-up: {n_warm} epochs of {warm_loss}, then {num_epochs - n_warm} of "
          f"{cfg.training.loss} (optimizer reset; noise from {noise_init})")
    model, history = training_runner(
        model=model, model_input=model_input, cfg=cfg, opt_state=opt_state, optimizer=optimizer,
        loss_fn=loss_factory(warm_loss), log_callback=log_callback,
        checkpoint_callback=checkpoint_callback, args=args,
        num_epochs=n_warm, loss_name=warm_loss)

    if noise_init == "residuals":
        preds = model(model_input=model_input, args=args)
        noise = model.noise.init_from_residuals(preds, model_input.y, model.target_scaler)
        model = eqx.tree_at(lambda m: m.noise, model, noise)
        print("Noise from the warm-up residuals: " + ", ".join(
            f"{k} = {float(v):.4g}" for k, v in noise.scalar_params().items()))

    # fresh optimizer state: Adam's moments and the learning-rate schedules start over
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    model, history2 = training_runner(
        model=model, model_input=model_input, cfg=cfg, opt_state=opt_state, optimizer=optimizer,
        loss_fn=loss_fn, log_callback=log_callback, checkpoint_callback=checkpoint_callback,
        args=args, num_epochs=num_epochs - n_warm, epoch_offset=n_warm)

    history.pop("train/final_epoch", None)
    final_epoch = history2.pop("train/final_epoch")
    for k, v in history2.items():
        history.setdefault(k, []).extend(v)
    history["train/final_epoch"] = final_epoch
    history["train/warmup_epochs"] = n_warm
    return model, history
