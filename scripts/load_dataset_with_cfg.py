"""
Utility to load and preprocess a dataset from the configs/data config group
without running a full Hydra experiment.

Usage (script):
    python scripts/load_dataset.py

Usage (import):
    from scripts.load_dataset import load_dataset
    exp_data = load_dataset("covid_counts_max", "forecast")
    exp_data = load_dataset("seir_syn", "frac_holdout", overrides=["experiments.train_end=50"])
"""
from __future__ import annotations
from pathlib import Path
from omegaconf import OmegaConf, DictConfig
from src.data.data_pipeline import run_preprocessing
from src.data.data_structures import ExpData

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _PROJECT_ROOT / "configs"


def load_dataset(
    data: str = "covid_counts_max",
    experiments: str = "forecast",
    overrides: list[str] | None = None,
) -> ExpData:
    """
    Load and preprocess a dataset using configs from the data config group.

    Args:
        data:        Name of a file in configs/data/ (without .yaml).
        experiments: Name of a file in configs/experiments/ (without .yaml).
        overrides:   Optional dotlist overrides, e.g. ["experiments.train_end=50"].

    Returns:
        ExpData with training window, forecast window, scalers, t_scale, etc.
    """
    data_cfg = OmegaConf.load(_CONFIGS / "data" / f"{data}.yaml")
    exp_cfg  = OmegaConf.load(_CONFIGS / "experiments" / f"{experiments}.yaml")

    # resolve relative data path against project root
    data_cfg.path = str(_PROJECT_ROOT / data_cfg.path)

    cfg: DictConfig = OmegaConf.create({"data": data_cfg, "experiments": exp_cfg})

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    return run_preprocessing(cfg)


if __name__ == "__main__":
    exp_data = load_dataset()
    print(f"train points : {len(exp_data.training.ts)}")
    print(f"forecast points: {len(exp_data.forecast.ts)}")
    print(f"t_scale      : {exp_data.t_scale:.4f}")
    print(f"y_scale      : {exp_data.y_scale:.4f}")
