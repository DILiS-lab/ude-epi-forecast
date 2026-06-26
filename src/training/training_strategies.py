"""
Training strategies.

Responsibilities:
Defines training policies; standard, curriculum, two-stage, adaptive curriculum

returns instructions to the runner e.g.
{}
{"n_train", ...}
{"freeze", ["nn"]}
{"reset_plateau" : True}

Strategy outputs
-----------
Standard
    {}
    runner uses defaults

Index_Growth
    {"n_train": int}
    Request new prefix size

Two-stage
    {"freeze": ["nn"]}
    Freeze parameters (e.g. neural network)

{"reset_plateau": True}
    Reset plateau tracking (after revealing new data)

{"stop_stage": True}
    Exit current stage early

"""
# pylint: disable=unused-import
# pylint: disable=unused-argument
from __future__ import annotations
from typing import Any
from omegaconf import DictConfig
import equinox as eqx
from src.data.model_input import SeriesData

def standard(*,
        state: dict[str, Any],
    ):
    """
    Standard training (no curriculum).

    - full dataset at every epoch.
    - No slicing on train_input ("n_train" not set).

    Runner behavior:
    - Since "n_train" is not provided,
        the runner will pass the full `model_input`
        to train_step
    """
    del state
    train_strategy = {}
    return train_strategy

def index_growth(*,
        state: dict[str, Any],
        curriculum_divisor :int,
    ):
    """
    gradually increase the training data
    Increase the visible prefix every `curriculum_divisor` epochs:
        n_train = 2, 2, 3, 3, 4, ...
    This is epoch-based curriculum, not loss-adaptive curriculum.
    """
    epoch = state["local_epoch"]
    train_tot = state["train_total"]
    n = max(2, int(epoch // curriculum_divisor) + 2)
    n = min(n, train_tot)

    train_strategy = {"n_train": n}
    return train_strategy


def fixed_curriculum_cap(*, state: dict[str, Any],):
    """
    For non-adaptive i.e. fixed curriculum training
    """
    train_strategy = {"n_train": state["stage_cap"]}
    return train_strategy

def two_stage_freeze(*,
        state: dict[str, Any],
        switch_epoch:int,):
    """
    Two-stage optimization.

    1) freeze NN, and train prior
    2) unfreeze everything
    """
    epoch = state["local_epoch"]
    if epoch < switch_epoch:
        return {"freeze": ["nn"]}
    return {}



def observation_dropout(*,
        state: dict[str, Any],
        n_drop: int,
    ):
    """
    Random observation dropout: drop n_drop randomly-selected time
    points each epoch (time order preserved), simulating irregular sampling.

    Not compatible with NCDE — the runner will raise if the model is
    NcdeNode or NcdeUde.
    """
    del state
    return {"subsample_n_drop": n_drop}


def plateau_growth(*,
        grow_patience: int,
        grow_step: int,
        state: dict[str, Any],):
    """
    Adaptive curriculum

    - if loss has plateaued for "grow_patience" epochs
        reveal "grow_step" more points
    - runner clips growth to the current stage cap

    Requires curriculum mode:
    - stage_cap must be defined
    - current_n_train must be defined
    """
    stage_cap_raw = state["stage_cap"]
    if stage_cap_raw is None:
        raise ValueError(
            "plateau_growth requires curriculum mode, but state['stage_cap'] is None."
        )

    current_n_raw = state["current_n_train"]
    if current_n_raw is None:
        raise ValueError(
            "plateau_growth requires current_n_train, but got None."
        )

    stage_cap = int(stage_cap_raw)
    current_n = int(current_n_raw)
    growth_no_improve = int(state["growth_no_improve"])

    # If the current prefix has plateaued and we are still below the
    # stage boundary, reveal more data and reset plateau tracking.
    if growth_no_improve >= grow_patience and current_n < stage_cap:
        new_n = min(current_n + grow_step, stage_cap)
        # still must be less than stage_cap
        return {
            "n_train": new_n,
            "reset_plateau": True,
        }
    if growth_no_improve >= grow_patience and current_n >= stage_cap:
        return {
                "stop_stage": True, # not really used right now
        }
    # otherwise keep the current visibility
    return {
            "n_train": current_n,
            "reset_plateau": False,
        }
