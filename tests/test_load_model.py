"""
Loading a trained model (src/utils/load_run.py: load_model).

A model reloaded from its run folder must be exactly the trained model: re-running the
evaluation on it gives the same predictions the run saved. This includes runs saved before
nn_input_mode was a dict, whose config has an old name such as 'time', or no such key (a NODE).
"""
import shutil
import subprocess
from pathlib import Path
from typing import Any
import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf
from src.utils.load_run import _translate_old_nn_input_mode, load_model
from src.utils.post_run_analysis import build_run_analysis

# tests/ is a subfolder of the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]


def _train_tiny_run(run_dir: Path, *overrides: str) -> Path:
    """
    Train basic_run for 3 epochs, as a user would from the command line.

    Returns:
        run_dir - folder of the finished run

    Args:
        run_dir - folder to write the run to
        overrides - more Hydra overrides, e.g. "architecture=mlp"
    """
    cmd = [
        "uv", "run", "python", "main.py",  # CLI commands
        "presets=basic_run",

        # force Hydra run into pytest's temp directory
        "hydra.mode=RUN", # not multi
        f"hydra.run.dir={run_dir}",

        # tiny training
        "training.num_epochs=3",
        "training.print_every=4",

        # silence all output and external services
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
        *overrides,
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, check=False)
    return run_dir


@pytest.fixture(scope="module", name="run_dir")
def _run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Train a tiny run once; both reload tests of the UDE read its folder.

    Returns:
        run_dir - folder of the finished run

    Args:
        tmp_path_factory - pytest's maker of temporary folders that outlive a single test
    """
    return _train_tiny_run(tmp_path_factory.mktemp("reload") / "RELOAD_TEST")


def _assert_reloads_to_saved_predictions(run_dir: Path) -> None:
    """
    Reload the model and compare its predictions with the ones the run saved, exactly.

    Returns:
        None - fails the test if they differ

    Args:
        run_dir - folder of the finished run
    """
    model, loaded_run, exp_data = load_model(run_dir)
    analysis, _ = build_run_analysis(cfg=loaded_run.cfg, exp_data=exp_data, model=model)

    np.testing.assert_array_equal(analysis["preds_raw"], loaded_run.results["preds_raw"])


@pytest.mark.integration
def test_saved_model_reloads_to_the_same_predictions(run_dir: Path):
    """
    Train a tiny run, reload its model with load_model, and check the reloaded model's
    predictions equal the ones the run saved, exactly.
    """
    _assert_reloads_to_saved_predictions(run_dir)


@pytest.mark.integration
def test_run_saved_with_the_old_name_time_reloads(run_dir: Path, tmp_path: Path):
    """
    An old run is this run with nn_input_mode: time in its saved config. The network's
    in_size is read from that same config, so it must be translated before the model is built.
    """
    old_run = tmp_path / "OLD_RUN"
    shutil.copytree(run_dir, old_run)
    cfg_path = old_run / "hydra_config" / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    assert cfg.architecture.model.nn_input_mode == {"t": "raw"}   # the same input as 'time'
    cfg.architecture.model.nn_input_mode = "time"
    OmegaConf.save(cfg, cfg_path)

    _assert_reloads_to_saved_predictions(old_run)


@pytest.mark.integration
def test_node_saved_without_nn_input_mode_reloads(tmp_path: Path):
    """
    An old NODE run has no nn_input_mode and a plain in_size: 2, because its input was
    always [t, z]. It must come back as {t: raw, z: raw}.
    """
    old_run = _train_tiny_run(tmp_path / "OLD_NODE", "architecture=mlp")
    cfg_path = old_run / "hydra_config" / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    del cfg.architecture.model.nn_input_mode
    cfg.architecture.mlp.in_size = 2
    OmegaConf.save(cfg, cfg_path)

    _assert_reloads_to_saved_predictions(old_run)


# --- old names of nn_input_mode --------------------------------------------------

def _saved_cfg(**model_cfg: Any) -> DictConfig:
    """
    The part of a saved config that the translation reads.

    Returns:
        cfg - config with only the architecture.model block

    Args:
        model_cfg - the entries of that block, e.g. nn_cfg=None, nn_input_mode="full_state"
    """
    return OmegaConf.create({"architecture": {"model": model_cfg}})


def test_old_name_on_a_pure_ode_is_translated():
    """
    Old pure ODE configs say full_state although they have no network (nn_cfg: null),
    so the name means nothing there and the run must still load.
    """
    cfg = _saved_cfg(nn_cfg=None, nn_input_mode="full_state")
    _translate_old_nn_input_mode(cfg)
    assert cfg.architecture.model.nn_input_mode == {"t": "raw"}


def test_other_old_name_on_a_network_raises():
    """full_state fed the network t and z: loading it as {t: raw} would be a different model."""
    cfg = _saved_cfg(nn_cfg={"width_size": 8}, nn_input_mode="full_state")
    with pytest.raises(ValueError, match="old nn_input_mode 'full_state'"):
        _translate_old_nn_input_mode(cfg)


@pytest.mark.parametrize("model_cfg", [
    {"nn_cfg": {"width_size": 8}, "nn_input_mode": {"t": "raw", "I": "log"}},   # a new UDE run
    {"_target_": "src.models.mlp.MlpNode", "nn_cfg": {"out_size": 1},           # a new NODE run
     "nn_input_mode": {"z": "raw"}, "autonomous": False},
])
def test_new_configs_are_left_alone(model_cfg: dict[str, Any]):
    """Only the old names are touched."""
    cfg = _saved_cfg(**model_cfg)
    _translate_old_nn_input_mode(cfg)
    assert cfg.architecture.model == model_cfg


@pytest.mark.parametrize("autonomous, out_size, expected", [
    (False, 1, {"t": "raw", "z": "raw"}),
    (True, 1, {"z": "raw"}),                       # autonomous meant: no t
    (True, 2, {"z1": "raw", "z2": "raw"}),         # more than one latent state
])
def test_old_node_gets_the_input_it_was_trained_with(autonomous: bool, out_size: int,
                                                     expected: dict[str, str]):
    """An old NODE only had the switch autonomous, which the dict replaces."""
    cfg = _saved_cfg(_target_="src.models.mlp.MlpNode", nn_cfg={"out_size": out_size},
                     autonomous=autonomous)
    _translate_old_nn_input_mode(cfg)
    assert cfg.architecture.model.nn_input_mode == expected
    assert cfg.architecture.model.autonomous is False   # the model refuses True
