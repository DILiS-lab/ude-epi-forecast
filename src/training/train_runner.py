"""
Runner Script to run the training routine.
-----------------------------------

Two modes of training, selected by the presence of a `curriculum` block
in the training config:

1) Standard
    - no curriculum block; full dataset every epoch

2) Curriculum
    - stages reveal the data in temporally ordered fixed blocks
      [start, start + step, ..., train_total], where start and step are
      `start_fraction` and `step_fraction` of the training window rounded
      to whole points, so one config transfers across dataset lengths
    - the optimiser state is reset at each stage boundary
    - a stage ends early once the loss has not improved for `patience` epochs,
      or spends its whole share when `patience: null`

Stage
    outer curriculum loop
    hard upper bound on data visibility
    controlled by n_stage_cap

Epoch
    inner optimisation loop
    each epoch = one gradient update


- num_epochs        := total number of gradient steps, in both modes.
                       Under curriculum it is split evenly across stages,
                       with the remainder going to the final stage.
- n_stage_cap       := number of points visible in this stage
                       (None for standard training, meaning "all of them")
- stage_epochs      := each stage's share of num_epochs
- stage_input       := training data sliced to n_stage_cap
- model_input       := full training data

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
from src.data.data_structures import SeriesData, slice_window
from src.training.train_step import train_step
from src.training.loss_functions import rmse_loss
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
        log_callback=None,
        checkpoint_callback = None,
        args:Optional[Any]= None,
        num_epochs: Optional[int] = None,
        epoch_offset: int = 0,
        loss_cfg: Optional[Any] = None,
) -> tuple[eqx.Module, dict[str, list[float]]]:
    """
    Runner script that has the possibility for;
    1) standard
    2) curriculum with optimizer reset

    num_epochs, epoch_offset and loss_cfg are for a run split into phases (training.warmup,
    src/training/train_orchestrator.py): this call's epochs (default training.num_epochs), the
    number of epochs before it (so epochs count on across the phases), and the config of this
    phase's loss, for the printout (default training.loss).
    """
    train_cfg = cfg.training
    start_train_time = time.time()
    history: dict[str, list[float]] = {}

    # global parameters
    # patience counts non-improving epochs WITHIN a stage; `patience: null` disables
    # early stopping, so every stage spends its whole share of num_epochs
    patience_cfg = getattr(train_cfg, "patience", 5000)
    patience   = float("inf") if patience_cfg is None else int(patience_cfg)
    stage_tol  = float(getattr(train_cfg, "early_stop_tol", 1e-9))
    num_epochs = int(train_cfg.num_epochs if num_epochs is None else num_epochs)
    loss_cfg = train_cfg.loss if loss_cfg is None else loss_cfg

    # wall-clock limit: training stops after `max_train_minutes` and keeps the model so far, so a
    # run that gets stuck still ends normally (a SLURM kill would stop the whole sweep instead);
    # `max_train_minutes: null` or absent means no limit
    max_train_minutes = getattr(train_cfg, "max_train_minutes", None)
    deadline = (float("inf") if max_train_minutes is None
                else start_train_time + 60.0 * float(max_train_minutes))
    stopped_by_time = False

    train_total = int(model_input.ts.shape[0])

    # curriculum is active iff the config declares the block it needs
    cur_cfg = OmegaConf.select(cfg, "training.curriculum", default=None)
    is_curriculum = cur_cfg is not None



    # --------------------------------------------#
    # curriculum stages
    # --------------------------------------------#
    if is_curriculum:
        # fractions of the training window, so the same config transfers between
        # datasets of different length; absolute point counts do not
        start_fraction = float(cur_cfg.start_fraction)
        step_fraction  = float(cur_cfg.step_fraction)

        for key, frac in (("start_fraction", start_fraction),
                          ("step_fraction",  step_fraction)):
            if not 0.0 < frac <= 1.0:
                raise ValueError(
                    f"training.curriculum.{key} is a fraction of the training "
                    f"window and must be in (0, 1], got {frac}."
                )

        start_n = round(start_fraction * train_total)
        step_n  = round(step_fraction * train_total)

        # a fraction that rounds below the usable minimum means the config does
        # not suit this dataset's length -- say so rather than silently clamping
        if start_n < 2:
            raise ValueError(
                f"training.curriculum.start_fraction={start_fraction} of "
                f"{train_total} training points is {start_n}, below the minimum "
                f"of 2. Raise start_fraction."
            )
        if step_n < 1:
            raise ValueError(
                f"training.curriculum.step_fraction={step_fraction} of "
                f"{train_total} training points rounds to 0, so the stages would "
                f"not advance. Raise step_fraction."
            )

        # done by building a list of increasing caps
        # e.g. 10, 20, 30, ..
        stage_indices = list(
            range(start_n, int(train_total+1), step_n)
            )
        if stage_indices[-1] !=train_total:
            stage_indices.append(train_total)

    else:
        stage_indices = [None] # not curriculum

    # --------------------------------------------#
    # epoch budget
    # --------------------------------------------#
    # num_epochs is the total number of gradient steps.
    # with curriculum num_epochs is  split evenly across stages,
    # if there is a remainder, it's added to the final (full-data) stage.
    # NOTE :   A stage that early-stops leaves its share unused
    n_stages = len(stage_indices)
    stage_epochs = [num_epochs // n_stages] * n_stages
    stage_epochs[-1] += num_epochs % n_stages

    # useful for smoke testing & pytests
    if stage_epochs[0] < 1:
        raise ValueError(
            f"num_epochs={num_epochs} over {n_stages} curriculum stages gives the "
            f"early stages no epochs, so only the final stage would train. Raise "
            f"num_epochs above {n_stages}, or raise step_fraction to build fewer stages."
        )

    # The optimiser is reset at every stage boundary,
    # so if the amount of epochs is too few per stage, won't train well

    global_epoch = int(epoch_offset)

    # print only if any epoch rows will ever print. Compared with the run's total epochs, not
    # this call's: rows print at global epochs, so a phase of a split run (training.warmup)
    # shorter than print_every still prints its rows.
    # (always printed when print_every is set; experiments.print_to_terminal decides whether
    # it also reaches the terminal or only run.log)
    should_print = (
        bool(train_cfg.print_every)
        and int(train_cfg.print_every) < int(train_cfg.num_epochs)
    )
    if should_print:
        print(f"Loss: {pr.loss_label(loss_cfg)}  |  "
              f"prediction map: {type(model.predictor).__name__}")
        pr.print_header(model, loss_name=pr.loss_label(loss_cfg, short=True))



    #--------------------------------------#
    #  Stage Loop
    #--------------------------------------#
    for stage_id, (n_stage_cap, stage_num_epochs) in enumerate(zip(stage_indices, stage_epochs)):

        # NOTE reset optimizer state at each curriculum stage
        if is_curriculum:
            opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        # the visible window is fixed for the whole stage, so slice once here
        # rather than re-slicing identical arrays every epoch
        if n_stage_cap is None:
            stage_input = model_input          # full training data -> not curriculum
        else:
            stage_input = slice_window(model_input, slice(0, n_stage_cap))


        #-------------------------------#
        # initialise early stopping
        #-------------------------------#
        # early stopping within a stage
        stage_best_loss   = float("inf")
        stage_no_improve  = 0


        #--------------------------------------#
        #  Epoch Loop
        #--------------------------------------#
        for _ in range(stage_num_epochs):

            #----------------------------------------------#
            # One Gradient step
            #----------------------------------------------#
            # compute one step of standard gradient update

            #-----#
            #  jitting boundary
            model, opt_state, train_loss = train_step(
                model,
                opt_state,
                optimizer,
                loss_fn,
                model_input=stage_input,
                args=args # needed since we call model
            )
            #----#

            # calculate metrics every epoch
            epoch_metrics = run_logging.compute_metrics(
                epoch=global_epoch,
                train_loss=train_loss,
                model=model,
            )

            # log the stage
            if n_stage_cap is not None:  # curriculum
                epoch_metrics["train/stage"]     = int(stage_id)
                epoch_metrics["train/stage_cap"] = int(n_stage_cap)

            # early stopping / loss plateau tracking
            train_loss_epoch = float(epoch_metrics["train/loss"])


            #-------------------------------------#
            # Early stopping & advancement counters
            #-------------------------------------#
            # stage advancement
            if train_loss_epoch  < stage_best_loss - stage_tol:
                stage_best_loss  = train_loss_epoch
                stage_no_improve = 0
            else:
                stage_no_improve +=1

            # Append left to the right
            tu.append_to_store(epoch_metrics, history)

            # printing in terminal
            if should_print and global_epoch % int(train_cfg.print_every) == 0:
                elapsed = time.time() - start_train_time
                # real RMSE of the predictions, print epochs only (one extra forward solve)
                rmse = float(rmse_loss(model, stage_input, args))
                pr.print_update(model, epoch_metrics, elapsed, rmse=rmse)




            # log training progress for wandb & ml_flow
            # streamed during running
            if log_callback:
                log_callback(epoch_metrics, step=global_epoch)

            # total number of completed epochs
            global_epoch += 1

            #--------------------------------------#
            # Checkpointing
            # save a checkpoint, only the latest is kept
            #--------------------------------------#
            if checkpoint_callback and global_epoch % int(train_cfg.checkpoint_every) == 0:
                checkpoint_callback(global_epoch, model, opt_state)



            #--------------------------------------#
            # Early stopping condition
            #--------------------------------------#
            if stage_no_improve >= patience:
                break

            # wall-clock limit (see max_train_minutes above)
            if time.time() > deadline:
                stopped_by_time = True
                break

        # the break above only leaves the epoch loop; leave the stage loop too
        if stopped_by_time:
            print(f"Training stopped after {max_train_minutes} min (max_train_minutes), "
                  f"at epoch {global_epoch - 1}")
            break

    history["train/final_epoch"] = global_epoch - 1
    history["train/stopped_by_time"] = int(stopped_by_time)
    return model, history
