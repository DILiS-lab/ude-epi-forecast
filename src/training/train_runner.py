"""
Runner Script to run the training routine.
-----------------------------------

Since we have a lot of types of training
this script must be sufficiently general to support them

Stage
    outer curriculum loop
    hard upper bound on data visibility
    controlled by n_stage_cap


Epoch
    inner optimisation loop
    each epoch = one gradient update


- Stage := max number of indices available to optimizer (n_stage_cap)
- Epoch := may be smaller (current_n_train)

- Strategy := may adapt current n_train
    we have early stopping within a stage of curriculum
    allowing the optimizer to advance the amount of
    available data if the loss has plateaued

Note - strategy function sees full data
     - training step takes in sliced data but not a slice


- n_stage_cap       := maximum data visible in this stage (curric)
- current_n_train   := proposed num pts visible this epoch, may be less than n_stage_cap
- n_train_epoch     := actual num pts visible this epoch (guarded,clipped)
- epoch_model_input := sliced subset of training data
- model_input       := training data

Types of Training
------------------

1) Standard
    - no subslicing, full dataset every epoch, n_train = None

2) Curriculum
    - stages defines n_stage_cap
    - current_n_train = n_stage_cap

3) Adaptive
    - stage defines n_stage_cap
    - current_n_train grows if loss plateaus

"""
# import libraries
from __future__ import annotations
from typing import Any, Callable, Optional
import time
import optax
import equinox as eqx
from jaxtyping import Array, Float
from omegaconf import DictConfig, OmegaConf

# import local files
import jax
from src.data.window import slice_window, subsample_window
from src.data.model_input import SeriesData
from src.training.train_step import train_step
from src.training import training_utils as tu
import src.utils.printing_reporting as pr
from src.utils import run_logging

# recurrent types
StratFn = Callable[..., dict[str, Any]]
LossFn  = Callable[..., Float[Array, ""]]


def training_runner(
        model: Any,
        model_input: SeriesData,
        cfg: DictConfig,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformation,
        loss_fn: LossFn,
        strategy_fn: StratFn,
        log_callback=None,
        key=None,
        args:Optional[Any]= None,
) -> tuple[eqx.Module, dict[str, list[float]]]:
    """
    Runner script that has the possibility for;
    1) standard
    2) curriculum with optimizer reset
    3) two-stage
    4) per epoch overrides, allowing for adaptive training strat within a fixed cap
    """
    train_cfg = cfg.training
    start_train_time = time.time()
    history: dict[str, list[float]] = {}

    # global parameters
    patience = int(getattr(train_cfg, "patience", 5000))

    train_total = int(model_input.ts.shape[0])

    # test for if curriculum or not
    is_curriculum = str(train_cfg.name).lower() in ("curriculum", "adaptive_curriculum")





    # --------------------------------------------#
    # curriculum stages
    # --------------------------------------------#
    if is_curriculum:
        start_n = int(train_cfg.start_n_train)
        step_n = int(getattr(train_cfg, "step_n_train", 1))

        # done by building a list of increasing caps
        # e.g. 10, 20, 30, ..
        stage_indices = list(
            range(start_n, int(train_total+1), step_n)
            )
        if stage_indices[-1] !=train_total:
            stage_indices.append(train_total)

    else:
        stage_indices = [None] # not curriculum

    global_epoch = 0
    # starting window for stage 0 only; subsequent stages resume from where the previous stage ended.
    # config key is "initial_n_train" ("adaptive_start_n_train" kept as fallback for old configs)
    previous_n_train = int(
        getattr(train_cfg, "initial_n_train",
        getattr(train_cfg, "adaptive_start_n_train", 2))
    )



    #--------------------------------------#
    #  Stage Loop
    #--------------------------------------#
    for stage_id, n_stage_cap in enumerate(stage_indices):

        # NOTE reset optimizer state at each curriculum stage
        if is_curriculum:
            opt_state = optimizer.init(eqx.filter(model, eqx.is_array))



        #-------------------------------#
        # initialise early stopping
        #-------------------------------#
        # passes to strategy
        # used to control curriculum advancement
        growth_best_loss  = float("inf")
        growth_no_improve = 0



        # early stopping within a stage
        stage_best_loss   = float("inf")
        stage_no_improve  = 0


        # initialise current_n_train for this stage.
        # strategy controls the actual n_train used each epoch;
        # this is just the starting value passed into state.
        if n_stage_cap is None:
            current_n_train = None
        else:
            # makes sure number of training points is at least (2) but less than the
            # number of points capped within a stage (n_stage_cap)
            current_n_train = max(2, min(previous_n_train, n_stage_cap))

        # print only on global_epoch = 0, and only if any epoch rows will ever print
        print_enabled = bool(OmegaConf.select(cfg, "experiments.print.enabled", default=True))
        if print_enabled and train_cfg.print_every and int(train_cfg.print_every) < int(train_cfg.num_epochs) and global_epoch == 0:
            pr.print_header(model)


        #--------------------------------------#
        #  Epoch Loop
        #--------------------------------------#
        grow_tol  = float(getattr(train_cfg, "grow_tol", 1e-6))
        # used for when plateau growth advances the curriculum window

        stage_tol = float(getattr(train_cfg, "early_stop_tol", 1e-9))
        # detects early stopping for the whole stage


        for local_epoch in range(int(train_cfg.num_epochs)):
            # state for adaptive strategies
            current_state = {
                "local_epoch": local_epoch,
                "current_n_train": current_n_train,
                "stage_cap": n_stage_cap,
                "train_total": train_total,
                "growth_no_improve": growth_no_improve,
                }



            #---------------------------------
            # Construct training strategy
            #--------------------------------
            # e.g. freeze, two-stage
            # strategy sees full training input not sub-sliced
            train_strategy = strategy_fn(
                state=current_state,
            )

            freeze = train_strategy.get("freeze", None)
            reset_plateau = bool(train_strategy.get("reset_plateau", False))
            stop_stage = bool(train_strategy.get("stop_stage", False))

            # stop before doing a wasted gradient step
            if stop_stage:
                break

            # adaptive: strategy may increase visible indces
            # fixed: prefix is locked to stage cap
            n_train_raw = train_strategy.get("n_train", n_stage_cap)
            n_train_raw   = int(n_train_raw) if n_train_raw is not None else None
            n_train_epoch = int(n_train_raw) if n_train_raw is not None else None

            # construct training input
            if n_train_epoch is not None:

                # enforce boundaries of stages
                # strategy cannot exceed current stage cap
                if n_stage_cap is not None:
                    # make n_train_epoch less than the cap
                    n_train_epoch = min(n_train_epoch, n_stage_cap)


                # enforce global bounds/guard
                n_train_epoch = max(2, min(n_train_epoch, train_total)) # guard

                # slice training data
                # enforce boundaries of stages
                epoch_model_input = slice_window(
                    model_input,
                    slice(0, n_train_epoch)
                    )


            else:
                # full training data -> not curriculum
                epoch_model_input = model_input

            # observation dropout (irregular-sampling strategy)
            subsample_n_drop = train_strategy.get("subsample_n_drop", None)
            if subsample_n_drop is not None:
                if type(model).__name__ in ("NcdeNode", "NcdeUde"):
                    raise RuntimeError(
                        "observation_dropout is not compatible with NCDE models — "
                        "the control path requires contiguous time points."
                    )
                epoch_key = (
                    jax.random.fold_in(key, global_epoch)
                    if key is not None
                    else jax.random.key(global_epoch)
                )
                epoch_model_input = subsample_window(
                    epoch_model_input, epoch_key, int(subsample_n_drop)
                )


            #----------------------------------------------#
            # One Gradient step
            #----------------------------------------------#
            # compute one step of standard gradient update

            #### jitting boundary
            model, opt_state, train_loss = train_step(
                model,
                opt_state,
                optimizer,
                loss_fn,
                model_input=epoch_model_input,
                freeze=freeze,
                args=args # needed here since we call model
            )

            # calculate metrics every epoch
            epoch_metrics = run_logging.compute_metrics(
                epoch=global_epoch,
                train_loss=train_loss,
                model=model,
            )

            # log the stage
            if n_train_epoch is not None:
                epoch_metrics["train/n_train"]   = int(n_train_epoch)

            if n_stage_cap is not None: # adaptive
                epoch_metrics["train/stage"]     = int(stage_id)
                epoch_metrics["train/stage_cap"] = int(n_stage_cap)

            # early stopping / loss plateau tracking
            train_loss_epoch = float(epoch_metrics["train/loss"])
            #last_loss = train_loss_epoch


            #-------------------------------------#
            # Early stopping & advancement counters
            #-------------------------------------#
            # growth & advancement
            if train_loss_epoch   < growth_best_loss - grow_tol:
                growth_best_loss  = train_loss_epoch
                growth_no_improve = 0
            else:
                growth_no_improve += 1

            # stage advancement
            if train_loss_epoch  < stage_best_loss - stage_tol:
                stage_best_loss  = train_loss_epoch
                stage_no_improve = 0
            else:
                stage_no_improve +=1

            # data just grew — reset both growth AND stage counters so the model
            # gets a full patience budget on the expanded dataset
            if reset_plateau:
                growth_best_loss = float("inf")
                growth_no_improve = 0
                stage_best_loss  = float("inf")
                stage_no_improve = 0

            # carry forward the latest chosen prefix
            if n_train_epoch is not None:
                current_n_train = n_train_epoch

            # Append left to the right
            tu.append_to_store(epoch_metrics, history)

            # printing in terminal
            if print_enabled and train_cfg.print_every and int(train_cfg.print_every) < int(train_cfg.num_epochs) and global_epoch % int(train_cfg.print_every) == 0:
                elapsed = time.time() - start_train_time
                pr.print_update(model, epoch_metrics, elapsed)




            # calculate expensive diagnostics (norms) every "diag_every" number of epochs
            if train_cfg.diag_every and (global_epoch % int(train_cfg.diag_every)) == 0:
                diagnostics = tu.calc_diagnostics(
                                    epoch=global_epoch,
                                    model=model,
                                    model_input=epoch_model_input)

                # Appends left onto the right (mutating function)
                tu.append_to_store(diagnostics, history)

                # logging
                if log_callback:
                    log_callback(diagnostics, step=global_epoch)

            # log training progress for wandb
            # streamed during running
            if log_callback:
                log_callback(epoch_metrics, step=global_epoch)

            # total number of epochs
            global_epoch += 1



            #--------------------------------------#
            # Early stopping condition
            #--------------------------------------#
            if stage_no_improve >= patience:
                break

        if current_n_train is not None:
            previous_n_train = current_n_train

    history["train/final_epoch"] = global_epoch - 1
    return model, history
