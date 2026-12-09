"""
Orchestrator for training.

train_orchestrator
    -> builds loss_fn, optimizer, opt_state
    -> calls training_runner(...)

training_runner
    -> runs stage and epoch loops
    -> calls train_step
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
