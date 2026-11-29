# tests
import json
import numpy as np
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from src.utils.hydra_aggregator import scalar_or_nan, _select, _construction_columns, copy_plots
from src.utils.printing_reporting import sweep_values, short_error


def test_scalar_or_nan_reads_scalar():
    arrays = {"forecast/rmse": np.array(0.25)}
    assert scalar_or_nan(arrays, "forecast/rmse") == 0.25


def test_scalar_or_nan_missing_key_returns_nan():
    arrays = {}
    assert np.isnan(scalar_or_nan(arrays, "missing"))


def test_scalar_or_nan_vector_returns_nan():
    arrays = {"train/loss": np.array([1.0, 0.5])}
    assert np.isnan(scalar_or_nan(arrays, "train/loss"))


def test_select_reads_nested_value():
    cfg = OmegaConf.create({"models": {"model": {"interaction_type": "multiplicative"}}})
    assert _select(cfg, "models.model.interaction_type") == "multiplicative"


def test_select_missing_value_returns_default():
    cfg = OmegaConf.create({"models": {"name": "mlp"}})
    assert _select(cfg, "models.model.interaction_type") == "none"


def test_construction_columns_for_a_named_construction():
    cfg = OmegaConf.create({"architecture": {"model": {"construction": "parameter_additive"}}})
    assert _construction_columns(cfg) == {
        "construction": "parameter_additive",
        "interaction_level": "parameter",
        "interaction_type": "additive",
    }


def test_construction_columns_for_a_run_saved_before_constructions():
    """Old runs carry the level and type fields directly and no construction."""
    cfg = OmegaConf.create({"architecture": {"model": {
        "interaction_level": "process", "interaction_type": "perturbative"}}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "process",
        "interaction_type": "perturbative",
    }


def test_construction_columns_for_a_pure_prior():
    cfg = OmegaConf.create({"architecture": {"model": {"construction": "none"}}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "none",
        "interaction_type": "none",
    }


def test_construction_columns_for_an_mlp():
    cfg = OmegaConf.create({"architecture": {"name": "mlp"}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "none",
        "interaction_type": "none",
    }


def test_sweep_values_reads_preset_and_command_line_sweeps():
    """Swept keys come from the preset (hydra.sweeper.params) and the command line;
    a plain override (data=covid) is not a sweep; the command line replaces the preset's list."""
    cfg = OmegaConf.create({"hydra": {
        "sweeper": {"params": {"priors": "si,sir"}},
        "overrides": {"task": ["presets=x", "experiments.seed=1,2", "data=covid"]},
    }})
    assert sweep_values(cfg) == {"priors": ["si", "sir"], "experiments.seed": ["1", "2"]}

    cfg.hydra.overrides.task.append("priors=sir,seir")
    assert sweep_values(cfg)["priors"] == ["sir", "seir"]


def test_short_error_names_known_errors_and_keeps_one_line_of_others():
    """A known error (Diffrax max_steps, buried in a JAX traceback) gets its short name;
    any other error keeps only its first line."""
    jax_error = ("EquinoxRuntimeError: Above is the stack outside of JIT.\n  File ...\n"
                 "equinox.EquinoxRuntimeError: The maximum number of solver steps was reached. "
                 "Try increasing `max_steps`.\n")
    assert short_error(jax_error) == "max_steps reached"
    assert short_error("ValueError: boom\nmore detail") == "ValueError: boom"
    assert short_error("") == ""


def test_copy_plots_copies_completed_runs_and_keeps_the_originals(tmp_path):
    """copy_plots (called by hand) copies only completed runs' plots, prefixed with the run
    number; the runs keep theirs, so calling it twice works."""
    for run_num, status in [(0, "completed"), (1, "failed")]:
        run_dir = tmp_path / str(run_num)
        (run_dir / "plots").mkdir(parents=True)
        (run_dir / "run_info.json").write_text(json.dumps({"status": status}), encoding="utf-8")
        (run_dir / "plots" / "master_panel.png").write_bytes(b"not a real png")
    out_dir = tmp_path / "aggregate_x"

    copy_plots(tmp_path, out_dir)
    copy_plots(tmp_path, out_dir)

    assert (tmp_path / "0" / "plots" / "master_panel.png").exists()        # the run kept it
    assert sorted(p.name for p in (out_dir / "plots").iterdir()) == ["run_0_master_panel.png"]
