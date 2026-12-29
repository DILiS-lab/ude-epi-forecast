"""
Scripts for functions for unpacking a saved dataset after a run e.g. in a jupyter notebook

loads a chosen experiment (path)

note : can not use .item() on arrays since they are not size 1 objects
       more tricky to do this with dictionary style data (cfg_ , ode_param)
       need to store the Python "object" as a 0-dim Numpy array of dtype = object



Note : could combine metadata loops - choosing not to for clarity
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import yaml
import pandas as pd
from omegaconf import OmegaConf, DictConfig
import equinox as eqx
# local imports
from src.utils.config_resolvers import register_config_resolvers
from src.data import load_preprocess, build_exp_data
from src.data.data_structures import ExpData
from src.models.mlp import latent_state_names
from src.models.model_builder import build_model
from src.models.model_utils.ode_init import run_key


def load_model(run_dir: Path)-> tuple[eqx.Module, LoadedRun, ExpData]:
    """
    This function loads a trained model (deserialising)
    https://docs.kidger.site/equinox/examples/serialisation/

    Much of the ingredients we need are in the Hydra configs and loaded_run dataclass
    This requires assembling most of the pipeline

    Returns:
    trained_model - trained equinox model
    loaded_run - LoadedRun dataclass of configs & results
    exp_data - ExpData ; training data, forecast window, metadata, t_scale, N

    Args:
    run_dir - directory of the saved run
    """
    # 1) register config resolvers to interpret configs
    # we use resolvers for nn_input_size
    register_config_resolvers()

    # 2) load the configs
    loaded_run: LoadedRun = load_hydra_run(run_dir)
    model_path = loaded_run.run_dir / "model.eqx"
    if not model_path.exists():
        raise FileNotFoundError(f"No model.eqx in {loaded_run.run_dir}")
    # runs saved before nn_input_mode was a dict
    _translate_old_nn_input_mode(loaded_run.cfg)

    # 3) make the data path absolute
    # the config has paths relative to the repo folder
    abs_path = _project_root_from_this_file() / loaded_run.cfg.data.path
    loaded_run.cfg.data.path = str(abs_path)

    # 4) build experiment data
    raw = load_preprocess(loaded_run.cfg.data)
    exp_data = build_exp_data(loaded_run.cfg, raw)  # split & scale


    # 5) build skeleton
    # this is a randomly-initialised model with the same structure as our trained model
    # deserialising then fills in our saved weights and values into the skeleton

    # the run's own key: static fields (e.g. a fixed_value drawn at random) are not in model.eqx
    throwaway_key = run_key(loaded_run.cfg)
    # build model needs a key (our contract requires passing it to z0 constructor)
    # but model is overwritten
    skeleton = build_model(loaded_run.cfg, exp_data, throwaway_key)

    # 6) assemble trained model
    trained_model = eqx.tree_deserialise_leaves(loaded_run.run_dir / "model.eqx", like=skeleton)

    return trained_model, loaded_run, exp_data




def _translate_old_nn_input_mode(cfg: DictConfig) -> None:
    """
    Until December 2026 nn_input_mode was one name for the whole input ('time', 'full_state', ...),
    and saved configs still have it. The model only accepts the dict, so the name is
    replaced here, the only place that knows the old names.

    Returns:
        None - changes cfg in place:
            'time'                       {t: raw}
            any name on a pure ODE       {t: raw}, not used: there is no network
            a NODE without the key       {t: raw, z: raw}, it always saw [t, z];
                                         {z: raw} if it was autonomous
            a dict                       unchanged

    Args:
        cfg - the saved run's full config

    Raises:
        ValueError - another old name on a model with a network. No saved UDE run has one.
    """
    model_cfg = cfg.architecture.model
    old_name = model_cfg.get("nn_input_mode")

    # a NODE had no nn_input_mode, only autonomous
    if old_name is None and str(model_cfg.get("_target_")).endswith("MlpNode"):
        nn_input_mode = {name: "raw" for name in latent_state_names(int(model_cfg.nn_cfg.out_size))}
        if not model_cfg.get("autonomous", False):
            nn_input_mode["t"] = "raw"
        model_cfg.nn_input_mode = nn_input_mode
        model_cfg.autonomous = False
        return

    if not isinstance(old_name, str):
        return

    has_network = model_cfg.get("nn_cfg") is not None      # nn_cfg: null in the pure ODE configs
    if has_network and old_name != "time":
        raise ValueError(f"this run was saved with the old nn_input_mode {old_name!r}; "
                         f"only 'time' is translated to the new dict")
    model_cfg.nn_input_mode = {"t": "raw"}


def _project_root_from_this_file() -> Path:
    # .../src/utils/load_run.py -> .../ (repo root)
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LoadedRun:
    """
    A stored hydra run

    Everything read back from one saved run folder (see load_hydra_run).
    frozen=True: the fields can't be reassigned after loading,
    but the objects inside them (e.g. cfg) can still be edited.

    Attributes:
    run_dir: Path                   # absolute path of the run folder
    results: dict[str, np.ndarray]   # *_results.npz: preds_raw, train/loss, ...
    cfg: DictConfig                 # the full config the run used (hydra_config/config.yaml)
    hydra_cfg: dict[str, Any]       # Hydra's own settings (hydra.yaml), read as plain YAML
    overrides: list[str]            # what was typed on the command line (overrides.yaml)
    """
    run_dir : Path
    results : dict[str, np.ndarray]
    cfg : DictConfig
    hydra_cfg : dict[str, Any]
    overrides: list[str]


def _read_yaml(path: Path) -> Any:
    """
    Converts yaml to path
    """
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)





def load_hydra_run(run_dir: Path, *, results_name: str = "*_results.npz")->LoadedRun:
    """
    Script to load a completed Hydra run
    """
    run_dir = Path(run_dir).expanduser().resolve()
    results_path = find_results_file(run_dir, results_name)
    hydra_dir = find_hydra_metadata_dir(run_dir)
    cfg_path = hydra_dir / "config.yaml"
    hydra_cfg_path = hydra_dir / "hydra.yaml"
    overrides_path = hydra_dir / "overrides.yaml"

    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing Hydra config snapshot: {cfg_path}")

    # arrays of results
    with np.load(results_path, allow_pickle=False) as npz:
        results = {key: npz[key] for key in npz.files}

    # configs
    cfg = OmegaConf.load(cfg_path)  # DictConfig
    hydra_cfg = _read_yaml(hydra_cfg_path) if hydra_cfg_path.exists() else {}
    overrides = _read_yaml(overrides_path) if overrides_path.exists() else []
    overrides = overrides if isinstance(overrides, list) else [str(overrides)]

    return LoadedRun(
        run_dir=run_dir,
        results=results,
        cfg=cfg,
        hydra_cfg=hydra_cfg,
        overrides=overrides,
    )



def find_results_file(run_dir: Path, results_name : str = "*_results.npz")->Path:
    """
    Inside a Hydra run directory find the files
    <preset>_<model>_results.npz
    """
    run_dir = Path(run_dir).expanduser().resolve()
    matches = sorted(run_dir.glob(results_name))

    if len(matches) ==0:
        raise FileNotFoundError(
            f" Couldn't find results matching {results_name} in {run_dir}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple result files found in one run directory {run_dir}: {matches}"
        )
    return matches[0]

def find_hydra_metadata_dir(run_dir: Path) -> Path:
    """
    Find Hydra metadata directory inside one run.

    Depending on Hydra config, metadata may be stored in:

        hydra_config/
        .hydra/
    """
    run_dir = Path(run_dir).expanduser().resolve()

    candidates = [
        run_dir / "hydra_config",
        run_dir / ".hydra",
    ]

    for candidate in candidates:
        if (candidate / "config.yaml").exists():
            return candidate

    raise FileNotFoundError(
        f"No Hydra config.yaml found in {run_dir}. "
        f"Tried: {[str(c / 'config.yaml') for c in candidates]}"
    )



def latest_run(outputs_dir: str | Path = "outputs") -> Path:
    """
    finds the latest Hydra run's Path
    need to be careful could be .hydra/ or hydra_config/

    e.g.
         outputs/2026-05-07/12-00-00/
            hydra_config/
                config.yaml
            default_mlp_results.npz

    returns the path to the latest run
    """
    outputs_dir = Path(outputs_dir).expanduser()
    if not outputs_dir.is_absolute():
        outputs_dir = _project_root_from_this_file() / outputs_dir
    outputs_dir = outputs_dir.resolve()

    metadata_dirs: list[Path] = []

    for metadata_name in (".hydra", "hydra_config"):
        metadata_dirs.extend(
            path for path in outputs_dir.rglob(metadata_name)
            if path.is_dir()
        )

    if not metadata_dirs:
        raise FileNotFoundError(f"No Hydra runs found under {outputs_dir}")

    run_dirs = [metadata_dir.parent for metadata_dir in metadata_dirs]

    latest_path = max(run_dirs, key=lambda path: path.stat().st_mtime)

    return latest_path



def load_aggregated(aggregate_dir: str | Path,
                          )-> tuple[pd.DataFrame, dict[str,np.ndarray]]:
    """
    Load one aggregate hydra multirun directory

    Our aggregrate function generates;

    1) sweep_summary.csv - scalers
    2) arrays.npz

    Returns:
        summary_df - sweep_summary.csv, one row per completed run
        arrays - arrays.npz as {key: array}; {} if the folder has no arrays.npz

    Args:
        aggregate_dir - an aggregate folder, e.g. multirun/<date>/<time>/aggregate_<name>_<date>/
    """
    aggregate_dir = Path(aggregate_dir).expanduser().resolve()

    summary_path = aggregate_dir / "sweep_summary.csv"
    arrays_path = aggregate_dir/ "arrays.npz"

    if not summary_path.exists():
        raise FileNotFoundError(f"Missing sweep_summary.csv: {summary_path}")

    summary_df = pd.read_csv(summary_path)

    arrays: dict[str, np.ndarray] = {}
    if arrays_path.exists():
        with np.load(arrays_path,allow_pickle=False) as npz_file:
            for key in npz_file.files:
                arrays[key] = npz_file[key]

    else:
        print(f"No arrays.npz found at: {arrays_path}")
        print("Loaded sweep_summary.csv only.")

    return summary_df, arrays




def list_multirun_trajectory_counts(root: str | Path,
                                       ) -> pd.DataFrame:
    """
    List multiruns under a root directory.

    Expected structure:
        root/
            date/
                time/
                    0/
                    1/
                    2/

    Returns:
        [
            [date, time, num_digit_numbered_dirs],
            ...
        ]
    """
    root = Path(root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root}")

    rows = []

    for date_dir in sorted(root.iterdir()):
        if not date_dir.is_dir():
            continue

        for time_dir in sorted(date_dir.iterdir()):

            if not time_dir.is_dir():
                continue

            sweep_variables = swept_names_from_multirun(time_dir)

            num_trajectories = sum(
                child.is_dir() and child.name.isdigit()
                for child in time_dir.iterdir()
            )

            has_aggregate = any(
                child.is_dir() and "aggregate" in child.name
                for child in time_dir.iterdir()
            )

            model, preset = _extract_model_and_preset(time_dir)

            rows.append({
                "date" : date_dir.name,
                "time" : time_dir.name,
                "n_trajectories": num_trajectories,
                "path": time_dir.relative_to(root.parent),
                "has_aggregate": has_aggregate,
                "model": model,
                "preset": preset,
                "sweep_variables": ", ".join(sweep_variables)
                },)

    df = pd.DataFrame(rows)

    if len(df) == 0:
        print(f"No multirun directories found under: {root}")



    if len(df) > 0:
        df = df.sort_values(
            ["date", "time"],
            ascending=[False, False],
        ).reset_index(drop=True)

    return df




def _first_numbered_run_dir(multirun_dir: Path) -> Path | None:
    """
    Return the first numbered Hydra run dir inside one multirun directory.
    """
    run_dirs = [
        child for child in multirun_dir.iterdir()
        if child.is_dir() and child.name.isdigit()
    ]

    if len(run_dirs) == 0:
        return None

    return sorted(run_dirs, key=lambda path: int(path.name))[0]



def _extract_model_and_preset(multirun_dir: Path) -> tuple[str | None, str | None]:
    """
    Extract model and preset metadata from the first successful run in a multirun.
    """
    run_dir = _first_numbered_run_dir(multirun_dir)

    if run_dir is None:
        return None, None

    try:
        hydra_dir = find_hydra_metadata_dir(run_dir)
        cfg = OmegaConf.load(hydra_dir / "config.yaml")

        overrides_path = hydra_dir / "overrides.yaml"
        overrides = _read_yaml(overrides_path) if overrides_path.exists() else []
        overrides = overrides if isinstance(overrides, list) else [str(overrides)]

    except FileNotFoundError:
        return "unknown" , "unknown"

    model = "unknown"
    preset = "unknown"

    if hasattr(cfg, "architecture") and hasattr(cfg.architecture, "name"):
        model = str(cfg.architecture.name)

    for override in overrides:
        override = str(override)

        if override.startswith("models="):
            model = override.split("=", 1)[1]

        if override.startswith("presets="):
            preset = override.split("=", 1)[1]

    return model, preset



def swept_names_from_multirun(multirun_directory: str | Path) -> list[str]:
    """
    Return the short names of variables swept in a Hydra multirun.

    Example:
        experiments.seed=0,1,2
        models.mlp.width_size=32,64

    returns:
        ["seed", "width_size"]
    """
    multirun_directory = Path(multirun_directory).expanduser().resolve()
    multirun_yaml = multirun_directory / "multirun.yaml"

    if not multirun_yaml.exists():
        return ""

    sweep_cfg = OmegaConf.load(multirun_yaml)
    task_overrides = list(sweep_cfg.hydra.overrides.task)

    swept_names: list[str] = []

    for override in task_overrides:
        if "=" not in override:
            continue

        key, value = override.split("=", maxsplit=1)

        # Hydra sweep values usually appear as comma-separated values.
        # so if the values don't have it this wasn't the variable that was swept
        # but some other ride like don't show plots or something
        if "," not in value:
            continue

        # Keep only the last part:
        #   experiments.seed -> seed
        #   models.mlp.width_size -> width_size
        short_name = key.split(".")[-1]

        swept_names.append(short_name)

    return swept_names