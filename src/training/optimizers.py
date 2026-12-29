"""
Optimizer construction, with optional per-group settings (issue #84).

The model's trainable arrays fall into groups that behave very differently:
    kinetic         - model.prior: the kinetic parameters' raw values (KineticParameter.raw)
    initial_values  - model.z0_params (z0 block, IntegrationInitialCondition.raw) or
                      model.z0_free (old z0 path)
    noise           - model.noise: the observation model's parameters (issue #82; sigma, phi, s
                      or a variance network)
    default         - everything else: network weights (nn_raw, nn), trainable readouts, ...

Config:
    training:
      optimizer: {...}           # the default group; also every group not listed below
      param_groups:              # optional; without it one optimizer updates everything, as before
        kinetic:
          learning_rate: {init_value: 1e-2}
        initial_values:
          learning_rate: {init_value: 1e-2}

Each param_groups entry is merged over training.optimizer, so it only lists what differs
(above: the same Adam and schedule, a different initial learning rate). A full block with its
own _target_ replaces the optimizer for that group.

Usage:
    optimizer = build_optimizer(cfg.training)   # cached: the same config gives the same object
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
"""
from __future__ import annotations
from typing import Any

import hydra
import jax
import optax
from omegaconf import DictConfig, OmegaConf

DEFAULT_GROUP = "default"
# top-level model field -> group; any other field belongs to DEFAULT_GROUP
FIELD_GROUPS = {
    "prior": "kinetic",
    "z0_params": "initial_values",
    "z0_free": "initial_values",
    "noise": "noise",
}
GROUPS = (DEFAULT_GROUP, *dict.fromkeys(FIELD_GROUPS.values()))


def _field_name(path: tuple) -> str:
    """
    Returns:
        name - the top-level model field a leaf sits under, e.g. "prior" for .prior.beta.raw
    """
    first = path[0]
    return getattr(first, "name", getattr(first, "key", str(first)))


def param_group_labels(params: Any) -> Any:
    """
    The group of every trainable array, as a pytree with the structure of params.

    Returns:
        labels - params with each array leaf replaced by its group name (non-array leaves stay None)

    Args:
        params - the trainable part of the model, eqx.filter(model, eqx.is_array)
    """
    return jax.tree_util.tree_map_with_path(
        lambda path, _: FIELD_GROUPS.get(_field_name(path), DEFAULT_GROUP), params)


# one optimizer object per configuration and process: the jitted training step takes the
# optimizer as a static argument, compared by identity (optax transformations hold closures), so
# a new but equal optimizer per run would trace and compile the training again for every start
# a process trains
_OPTIMIZER_CACHE: dict[str, optax.GradientTransformation] = {}


def build_optimizer(train_cfg: DictConfig) -> optax.GradientTransformation:
    """
    build_optimizer_uncached, cached per configuration: the same training.optimizer and
    training.param_groups (after resolving interpolations) give the same optax object.

    Returns:
        optimizer - as build_optimizer_uncached

    Args:
        train_cfg - cfg.training
    """
    if not isinstance(train_cfg, DictConfig):
        train_cfg = OmegaConf.create(train_cfg)
    groups = OmegaConf.select(train_cfg, "param_groups", default=None)
    key = OmegaConf.to_yaml(OmegaConf.create({
        "optimizer": OmegaConf.to_container(train_cfg.optimizer, resolve=True),
        "param_groups": OmegaConf.to_container(groups, resolve=True) if groups else {},
    }))
    if key not in _OPTIMIZER_CACHE:
        _OPTIMIZER_CACHE[key] = build_optimizer_uncached(train_cfg)
    return _OPTIMIZER_CACHE[key]


def build_optimizer_uncached(train_cfg: DictConfig) -> optax.GradientTransformation:
    """
    The training optimizer: one optimizer from train_cfg.optimizer, or, with a
    train_cfg.param_groups block, one optimizer per group (optax.multi_transform).

    Returns:
        optimizer - optax GradientTransformation; init/update with eqx.filter(model, eqx.is_array)

    Args:
        train_cfg - cfg.training

    Raises:
        ValueError - a param_groups entry names an unknown group
    """
    groups_cfg = OmegaConf.select(train_cfg, "param_groups", default=None)
    if not groups_cfg:
        return hydra.utils.instantiate(train_cfg.optimizer)

    unknown = set(groups_cfg) - set(GROUPS)
    if unknown:
        raise ValueError(
            f"training.param_groups: unknown group(s) {sorted(unknown)}; expected some of "
            f"{[g for g in GROUPS if g != DEFAULT_GROUP]} (the default group is training.optimizer)")

    # resolve first: interpolations such as ${training.num_epochs} need the full config
    default = OmegaConf.to_container(train_cfg.optimizer, resolve=True)
    transforms = {DEFAULT_GROUP: hydra.utils.instantiate(default)}
    for group in GROUPS[1:]:
        if group in groups_cfg:
            override = OmegaConf.to_container(groups_cfg[group], resolve=True)
            block = OmegaConf.merge(default, override) if "_target_" not in override else override
            transforms[group] = hydra.utils.instantiate(block)
        else:
            transforms[group] = transforms[DEFAULT_GROUP]
    return optax.multi_transform(transforms, param_group_labels)


def describe_optimizer(train_cfg: DictConfig) -> str:
    """
    Returns:
        text - one line per group with its optimizer and initial learning rate, for the run printout
    """
    groups_cfg = OmegaConf.select(train_cfg, "param_groups", default=None) or {}
    default = OmegaConf.to_container(train_cfg.optimizer, resolve=True)

    def _line(group: str, block: dict) -> str:
        lr = block.get("learning_rate")
        lr = lr.get("init_value", lr) if isinstance(lr, dict) else lr
        return f"  {group:15s} {str(block.get('_target_', '?')).split('.')[-1]:10s} lr {lr}"

    lines = [_line(DEFAULT_GROUP, default)]
    for group in GROUPS[1:]:
        if group in groups_cfg:
            override = OmegaConf.to_container(groups_cfg[group], resolve=True)
            block = OmegaConf.to_container(OmegaConf.merge(default, override)) \
                if "_target_" not in override else override
            lines.append(_line(group, block))
        else:
            lines.append(f"  {group:15s} (as default)")
    return "\n".join(lines)
