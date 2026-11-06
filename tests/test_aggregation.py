# tests
import numpy as np
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from src.utils.hydra_aggregator import scalar_or_nan, _select, _construction_columns
from src.utils.printing_reporting import sweep_values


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


def test_comparison_plots_made_per_swept_axis(tmp_path):
    """Each swept key with a summary column gets its three comparison plots, named after the
    column; a swept key with no column gets none."""
    from types import SimpleNamespace
    import pandas as pd
    from src.utils.plotting_aggregate import plot_comparisons_by_sweep

    n_runs, n_t, n_epochs = 4, 10, 5
    result = SimpleNamespace(
        out_dir=tmp_path,
        summary=pd.DataFrame({"prior": ["sir", "sir", "seir", "seir"], "seed": [0, 1, 0, 1],
                              "forecast_rel_rmse": [0.1, 0.2, 0.3, 0.4]}),
        arrays={"ts_raw": np.arange(n_t, dtype=float), "y_raw": np.ones(n_t),
                "preds_raw": np.ones((n_runs, n_t)), "train_loss": np.ones((n_runs, n_epochs))},
    )
    saved = plot_comparisons_by_sweep(result, ["priors", "experiments.seed", "not.a.column"])

    names = sorted(path.name for path in saved)
    assert names == sorted([
        "trajectory_comparison_prior.png", "trajectory_comparison_data_range_prior.png",
        "training_curve_comparison_prior.png",
        "trajectory_comparison_seed.png", "trajectory_comparison_data_range_seed.png",
        "training_curve_comparison_seed.png",
    ])
    assert all(path.exists() for path in saved)
