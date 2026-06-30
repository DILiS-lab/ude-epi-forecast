"""
Training strategies.

Responsibilities:
Defines training policies; standard, curriculum, two-stageq

Strategy outputs
-----------
Standard       {}                    runner uses full dataset each epoch
Curriculum     {"n_train": int}      runner slices to stage cap each epoch
Two-stage      {"freeze": ["nn"]}    freeze/unfreeze NN parameters
"""
# pylint: disable=unused-argument
from __future__ import annotations
from typing import Any


def standard(*, state: dict[str, Any]):
    """Full dataset every epoch — no slicing."""
    del state
    return {}


def fixed_curriculum_cap(*, state: dict[str, Any]):
    """Fixed curriculum: train on exactly stage_cap points each epoch.
    Stage advancement and early stopping are handled by the runner's patience."""
    return {"n_train": state["stage_cap"]}


def two_stage_freeze(*, state: dict[str, Any], switch_epoch: int):
    """Freeze NN for epochs 0..switch_epoch-1, then train jointly."""
    if state["local_epoch"] < switch_epoch:
        return {"freeze": ["nn"]}
    return {}
