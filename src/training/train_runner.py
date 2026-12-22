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
    - every stage spends its whole share of num_epochs

Stage
    outer curriculum loop
    hard upper bound on data visibility
    controlled by n_stage_cap

Epoch
    inner optimisation loop
    each epoch = one gradient update
    all epochs of a stage run as one jax.lax.scan (train_step.train_epochs), so
    the stage is one compiled call and the history arrives at the end of the stage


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
import optax
import equinox as eqx
from jaxtyping import Array, Float
from omegaconf import DictConfig, OmegaConf

# import local files
from src.data.data_structures import SeriesData, slice_window
from src.training.train_step import train_epochs
from src.utils import run_logging


def training_runner(
        model: Any,
        model_input: SeriesData,
        cfg: DictConfig,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformation,
        loss_fn: Callable[..., Float[Array, ""]],
        log_callback=None,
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
    phase's loss. The runner no longer prints a table, so loss_cfg is not used here: the run
    report (printing_reporting.write_run_report) reads each phase's loss from the config.
    """
    train_cfg = cfg.training
    history: dict[str, list[float]] = {}

    # global parameters
    num_epochs = int(train_cfg.num_epochs if num_epochs is None else num_epochs)
    del loss_cfg  # see docstring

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

    #--------------------------------------#
    #  Stage Loop
    #--------------------------------------#
    # every stage's epochs run as one scan (train_epochs): the model stays on the device for
    # the whole stage, so nothing is printed per epoch. The table that used to be printed every
    # print_every epochs is written from the history after the run (run_report.txt, main.py)
    for stage_id, (n_stage_cap, stage_num_epochs) in enumerate(zip(stage_indices, stage_epochs)):

        # NOTE reset optimizer state at each curriculum stage
        if is_curriculum:
            opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        # the visible window is fixed for the whole stage
        if n_stage_cap is None:
            stage_input = model_input          # full training data -> not curriculum
        else:
            stage_input = slice_window(model_input, slice(0, n_stage_cap))

        #-----#
        #  jitting boundary: all of this stage's epochs, with each epoch's metrics
        model, opt_state, stage_metrics = train_epochs(
            model,
            opt_state,
            optimizer,
            loss_fn,
            stage_num_epochs,
            model_input=stage_input,
            args=args # needed since we call model
        )
        #----#

        # one device-to-host transfer for the whole stage, one row per epoch
        columns: dict[str, list[float]] = run_logging.metric_columns(
            stage_metrics, first_epoch=global_epoch)

        # the stage, on every epoch of it
        if n_stage_cap is not None:  # curriculum
            columns["train/n_train"]   = [float(n_stage_cap)] * stage_num_epochs
            columns["train/stage"]     = [float(stage_id)] * stage_num_epochs
            columns["train/stage_cap"] = [float(n_stage_cap)] * stage_num_epochs

        for key, values in columns.items():
            history.setdefault(key, []).extend(values)

        # total number of completed epochs
        global_epoch += stage_num_epochs

    # log training progress for wandb & ml_flow: one row per epoch, as before, but after
    # training instead of during it (the epochs of a stage are only on the host at its end)
    if log_callback:
        first = int(epoch_offset)
        for i in range(global_epoch - first):
            row: dict[str, Any] = {k: v[i] for k, v in history.items()}
            for key in _INT_COLUMNS:
                if key in row:
                    row[key] = int(row[key])
            log_callback(row, step=first + i)

    history["train/final_epoch"] = global_epoch - 1
    return model, history


# counters among the history columns; history stores them as floats, the loggers get ints
_INT_COLUMNS = ("train/epoch", "train/n_train", "train/stage", "train/stage_cap")
