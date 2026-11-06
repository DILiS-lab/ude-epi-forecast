"""
Unit tests for src/models/model_utils/ode_init.py

Tests:
    test_start_labels_multistart - sampled / no_start_dist / hold_fixed / not_trainable

(write_ode_init_record is exercised by tests/test_hydra_callbacks.py.)
"""
import numpy as np
from omegaconf import OmegaConf

# local
from src.models.model_utils.initialisation_samplers import KINETIC_PARAMETER_TARGET
from src.models.model_utils.ode_init import ode_init_info


def _prior():
    """
    A small prior block, one kinetic parameter of each kind, in this yaml order:
        beta  - trainable, start_dist
        rho   - trainable, no start_dist
        gamma - trainable, start_dist
        sigma - not trainable, has start_dist
    """
    return OmegaConf.create({
        "_target_": "src.priors.seir.PriorSeir",
        "_recursive_": False,
        "beta": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 2.0,
                 "value": 0.3, "trainable": True,
                 "start_dist": {"dist_type": "log_uniform", "min_value": 0.15, "max_value": 1.5}},
        "rho": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.01, "upper": 1.0,
                "value": 0.5, "trainable": True},
        "gamma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 0.8,
                  "value": 0.14, "trainable": True,
                  "start_dist": {"dist_type": "uniform", "min_value": 0.1, "max_value": 0.25}},
        "sigma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.02, "upper": 1.0,
                  "value": 0.2, "trainable": False,
                  "start_dist": {"dist_type": "log_uniform", "min_value": 0.17, "max_value": 0.45}},
    })


def test_start_labels_multistart():
    """
    The json says why each parameter starts where it does. With gamma held: beta sampled,
    rho no start_dist, gamma hold_fixed, sigma not trainable; only beta has u values.
    """
    info = ode_init_info(prior_cfg=_prior(), prior_name="toy", method="multistart_latin_hyper_cube",
                         ode_init_seed=0, n_starts=3, hold_fixed=["gamma"],
                         sampled_params=["beta"], u_table=np.array([[0.1], [0.5], [0.9]]))

    starts = {name: p["start"] for name, p in info["parameters"].items()}
    assert starts == {"beta": "sampled", "rho": "no_start_dist",
                      "gamma": "hold_fixed", "sigma": "not_trainable"}
    assert info["u"] == {"beta": [0.1, 0.5, 0.9]}

