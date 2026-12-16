"""
Unit tests for src/models/model_utils/ode_init.py

Tests:
    test_start_labels_multistart - the method (drawn) / fixed_initial_value (no start_dist)
    test_z0_entries_described_after_kinetic - z0 entries described too (z0.E), after the kinetic
                                              ones; a fixed entry without bounds; no S
    test_run_key_per_multistart_row - fixed run: PRNGKey(seed); multistart row r: the salted
                                      fold_in of r

(write_ode_init_record is exercised by tests/test_hydra_callbacks.py.)
"""
import jax
import numpy as np
from omegaconf import OmegaConf

# local
from src.models.model_utils.initialisation_samplers import (KINETIC_PARAMETER_TARGET,
                                                            INITIAL_CONDITION_TARGET)
from src.models.model_utils.ode_init import build_ode_init, ode_init_info, run_key, RUN_KEY_SALT


def _prior():
    """
    The kinetic block of an SEIRS prior: its four parameters, one of each kind, in this yaml order:
        beta  - trainable, start_dist
        gamma - trainable, start_dist
        sigma - not trainable, has start_dist
        omega - trainable, no start_dist (waning, R -> S)
    """
    return OmegaConf.create({
        "_target_": "src.priors.seirs.PriorSeirs",
        "_recursive_": False,
        "beta": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 2.0,
                 "value": 0.3, "trainable": True,
                 "start_dist": {"dist_type": "log_uniform", "min_value": 0.15, "max_value": 1.5}},
        "gamma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.05, "upper": 0.8,
                  "value": 0.14, "trainable": True,
                  "start_dist": {"dist_type": "uniform", "min_value": 0.1, "max_value": 0.25}},
        "sigma": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.02, "upper": 1.0,
                  "value": 0.2, "trainable": False,
                  "start_dist": {"dist_type": "log_uniform", "min_value": 0.17, "max_value": 0.45}},
        "omega": {"_target_": KINETIC_PARAMETER_TARGET, "lower": 0.001, "upper": 0.5,
                  "value": 0.01, "trainable": True},
    })


def test_start_labels_multistart():
    """
    The json says why each parameter starts where it does. beta, gamma and sigma have a
    start_dist, so they are drawn and labelled with the method (sigma too, though it doesn't
    train); omega has none and starts at its value. Only the drawn ones have u values.
    """
    info = ode_init_info(prior_cfg=_prior(), prior_name="toy", method="multistart_latin_hyper_cube",
                         ode_init_seed=0, n_starts=3,
                         sampled_params=["beta", "gamma", "sigma"],
                         u_table=np.array([[0.1, 0.2, 0.3], [0.5, 0.6, 0.7], [0.9, 0.8, 0.4]]))

    starts = {name: p["start"] for name, p in info["parameters"].items()}
    assert starts == {"beta": "multistart_latin_hyper_cube",
                      "gamma": "multistart_latin_hyper_cube",
                      "sigma": "multistart_latin_hyper_cube",
                      "omega": "fixed_initial_value"}
    assert info["u"] == {"beta": [0.1, 0.5, 0.9], "gamma": [0.2, 0.6, 0.8], "sigma": [0.3, 0.7, 0.4]}


def test_z0_entries_described_after_kinetic():
    """
    z0 entries get the same description as kinetic parameters, after them, named as the table's
    columns (z0.E): E has a start_dist, so it's drawn (labelled with the method); R has none and
    no bounds (not trainable), so it starts at its value with lower / upper None. S is
    MassConservation: no start of its own, no column, not described.
    """
    z0_cfg = OmegaConf.create({
        "S": {"_target_": "src.models.model_utils.initial_integration_condition.MassConservation"},
        "E": {"_target_": INITIAL_CONDITION_TARGET, "lower": 1, "upper": 1000, "value": 33,
              "trainable": True,
              "start_dist": {"dist_type": "log_uniform", "min_value": 16.5, "max_value": 66}},
        "R": {"_target_": INITIAL_CONDITION_TARGET, "value": 0},
    })
    info = ode_init_info(prior_cfg=_prior(), z0_cfg=z0_cfg, prior_name="toy",
                         method="multistart_latin_hyper_cube", ode_init_seed=0, n_starts=2,
                         sampled_params=["beta", "gamma", "sigma", "z0.E"],
                         u_table=np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]))

    parameters = info["parameters"]
    # kinetic first, then z0, each in yaml order; no S
    assert list(parameters) == ["beta", "gamma", "sigma", "omega", "z0.E", "z0.R"]
    assert parameters["z0.E"]["start"] == "multistart_latin_hyper_cube"
    assert parameters["z0.R"] == {"trainable": False, "start": "fixed_initial_value",
                                  "lower": None, "upper": None, "value": 0.0, "start_dist": None}
    assert info["u"]["z0.E"] == [0.4, 0.8]


def test_run_key_per_multistart_row():
    """
    run_key pins the run's key exactly, so runs stay reproducible from (seed, row):
    a fixed_initial_value run keeps PRNGKey(seed) (unchanged from before multistarts got
    their own keys); multistart row r gets fold_in(fold_in(PRNGKey(seed), RUN_KEY_SALT), r).
    """
    seed = 3
    fixed = OmegaConf.create({"experiments": {"seed": seed},
                              "ode_init": {"method": "fixed_initial_value"}})
    np.testing.assert_array_equal(run_key(fixed), jax.random.PRNGKey(seed))

    salted = jax.random.fold_in(jax.random.PRNGKey(seed), RUN_KEY_SALT)
    for method in ("multistart_latin_hyper_cube", "multistart_seeds"):
        for row in (0, 1):
            multistart = OmegaConf.create({"experiments": {"seed": seed},
                                           "ode_init": {"method": method, "row": row}})
            np.testing.assert_array_equal(run_key(multistart), jax.random.fold_in(salted, row))


def test_seed_multistart_has_no_ode_start():
    """multistart_seeds: no table; every row keeps the yaml values (only its key differs)."""
    cfg = OmegaConf.create({"ode_init": {"method": "multistart_seeds", "row": 3}})
    assert build_ode_init(cfg) == ({}, {})
