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

"""
# import libraries
from __future__ import annotations
from typing import Any, Callable, Optional
import time
import optax
import equinox as eqx
from jaxtyping import Array, Float
from omegaconf import DictConfig, OmegaConf

# just for
import jax.numpy as jnp
import jax.tree_util as jtu

# import local files
from src.data.data_structures import SeriesData, slice_window
from src.training.train_step import train_step
from src.training import training_utils as tu
import src.utils.printing_reporting as pr
from src.utils import run_logging


def training_runner(
        model: Any,
        model_input: SeriesData,
        cfg: DictConfig,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformation,
        loss_fn: Callable[..., Float[Array, ""]],
        strategy_fn: Callable[..., dict[str, Any]],
        log_callback=None,
        args:Optional[Any]= None,
) -> tuple[eqx.Module, dict[str, list[float]]]:
    """
    Runner script that has the possibility for;
    1) standard
    2) curriculum with optimizer reset
    3) two-stage
    """
    train_cfg = cfg.training
    start_train_time = time.time()
    history: dict[str, list[float]] = {}

    # global parameters
    patience = int(getattr(train_cfg, "patience", 5000))

    train_total = int(model_input.ts.shape[0])

    # test for if curriculum or not
    is_curriculum = str(train_cfg.name).lower() == "curriculum"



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
    previous_n_train = int(getattr(train_cfg, "initial_n_train", 2))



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
        # early stopping within a stage
        stage_best_loss   = float("inf")
        stage_no_improve  = 0

        # tracks freeze->unfreeze transitions so the optimizer can be reset at the switch
        previous_freeze = None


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
            pr.print_header(model, loss_name=str(train_cfg.loss))


        #--------------------------------------#
        #  Epoch Loop
        #--------------------------------------#
        stage_tol = float(getattr(train_cfg, "early_stop_tol", 1e-9))
        # detects early stopping for the whole stage


         # TEMP: two-stage freeze demo, remove before merge
        _ref = model
        def _drift(now, ref):
            a = jtu.tree_leaves(eqx.filter(now, eqx.is_array))
            b = jtu.tree_leaves(eqx.filter(ref, eqx.is_array))
            return max((float(jnp.max(jnp.abs(x - y))) for x, y in zip(a, b)), default=0.0)
        print(f"{'epoch':>6} | {'max|d nn|':>10} | {'max|d prior|':>12}")


        for local_epoch in range(int(train_cfg.num_epochs)):
            current_state = {
                "local_epoch": local_epoch,
                "current_n_train": current_n_train,
                "stage_cap": n_stage_cap,
                "train_total": train_total,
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

            # NOTE reset optimizer state when a freeze is lifted (two-stage switch).
            # Adam keeps ONE global step count for the whole tree, so it advances during
            # the frozen phase while the frozen subtree's mu/nu stay at zero. Without a
            # reset the newly unfrozen parameters get a first update bias-corrected for
            # steps they never took.
            if previous_freeze is not None and freeze is None:
                opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

            previous_freeze = freeze

            # strategy may override n_train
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




            #----------------------------------------------#
            # One Gradient step
            #----------------------------------------------#
            # compute one step of standard gradient update

            # TEMP E1: single-step differential — frozen vs unfrozen from identical state
            if local_epoch == 0:
                _mA, _sA, _ = train_step(model, opt_state, optimizer, loss_fn,
                                         model_input=epoch_model_input, freeze=None, args=args)
                _mB, _sB, _ = train_step(model, opt_state, optimizer, loss_fn,
                                         model_input=epoch_model_input,
                                         freeze=("nn_corrections",), args=args)

                def _diff_report(tA, tB, label):
                    la = jtu.tree_flatten_with_path(eqx.filter(tA, eqx.is_array))[0]
                    lb = jtu.tree_flatten_with_path(eqx.filter(tB, eqx.is_array))[0]
                    print(f"--- E1 {label}: {len(la)} vs {len(lb)} array leaves ---")
                    if len(la) != len(lb):
                        print("    !! LEAF COUNT MISMATCH — structure changed")
                        return
                    n_diff = 0
                    for (pa, va), (_pb, vb) in zip(la, lb):
                        if va.shape != vb.shape:
                            print(f"    SHAPE {jtu.keystr(pa)}: {va.shape} vs {vb.shape}")
                            n_diff += 1
                        elif not bool(jnp.array_equal(va, vb)):
                            print(f"    DIFF  {jtu.keystr(pa)}  "
                                  f"maxabs={float(jnp.max(jnp.abs(va - vb))):.3e}")
                            n_diff += 1
                    print(f"    ({n_diff} differing leaves)")

                _diff_report(_mA, _mB, "model")
                _diff_report(_sA, _sB, "opt_state")

            #-----#
            #  jitting boundary
            model, opt_state, train_loss = train_step(
                model,
                opt_state,
                optimizer,
                loss_fn,
                model_input=epoch_model_input,
                freeze=freeze,
                args=args # needed since we call model
            )
            #----#




            if local_epoch % 25 == 0:
                print(f"{local_epoch:>6} | {_drift(model.nn_corrections, _ref.nn_corrections):>10.6f} "
                      f"| {_drift(model.z0_free, _ref.z0_free):>12.6f}")

            # calculate metrics every epoch
            epoch_metrics = run_logging.compute_metrics(
                epoch=global_epoch,
                train_loss=train_loss,
                model=model,
            )

            # log the stage
            if n_train_epoch is not None:
                epoch_metrics["train/n_train"]   = int(n_train_epoch)

            if n_stage_cap is not None:  # curriculum
                epoch_metrics["train/stage"]     = int(stage_id)
                epoch_metrics["train/stage_cap"] = int(n_stage_cap)

            # early stopping / loss plateau tracking
            train_loss_epoch = float(epoch_metrics["train/loss"])
            #last_loss = train_loss_epoch


            #-------------------------------------#
            # Early stopping & advancement counters
            #-------------------------------------#
            # stage advancement
            if train_loss_epoch  < stage_best_loss - stage_tol:
                stage_best_loss  = train_loss_epoch
                stage_no_improve = 0
            else:
                stage_no_improve +=1

            # carry forward the latest chosen prefix
            if n_train_epoch is not None:
                current_n_train = n_train_epoch

            # Append left to the right
            tu.append_to_store(epoch_metrics, history)

            # printing in terminal
            if print_enabled and train_cfg.print_every and int(train_cfg.print_every) < int(train_cfg.num_epochs) and global_epoch % int(train_cfg.print_every) == 0:
                elapsed = time.time() - start_train_time
                pr.print_update(model, epoch_metrics, elapsed, loss_name=str(train_cfg.loss))




            # calculate expensive diagnostics (norms) every "diag_every" number of epochs
            if train_cfg.diag_every and (global_epoch % int(train_cfg.diag_every)) == 0:
                diag_sol = model.solve(model_input=epoch_model_input)
                diagnostics = tu.calc_diagnostics(
                                    epoch=global_epoch,
                                    model=model,
                                    model_input=epoch_model_input,
                                    zs=diag_sol.ys)

                # Appends left onto the right (mutating function)
                tu.append_to_store(diagnostics, history)

                # logging
                if log_callback:
                    log_callback(diagnostics, step=global_epoch)

            # log training progress for wandb & ml_flow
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
