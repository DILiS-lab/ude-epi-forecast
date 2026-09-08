"""
Training strategies.

Responsibilities:
Defines training policies; standard, curriculum

Strategy outputs
-----------
Standard       {}                    runner uses full dataset each epoch
Curriculum     {"n_train": int}      runner slices to stage cap each epoch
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
