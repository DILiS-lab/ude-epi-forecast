"""
Top-level data pipeline entry point.

run_preprocessing() — full pipeline from a composed Hydra DictConfig.
load_dataset()      — Hydra-free convenience loader for notebooks/scripts;
                      reads YAML configs directly by name.

Typical uses:
    exp_data = load_dataset("covid_counts_max", "forecast")
    exp_data = load_dataset("seir_syn", "frac_holdout", overrides=["experiments.train_end=50"])
"""
from __future__ import annotations
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from src.data.preprocess import load_preprocess
from src.data.experiment_setup import build_exp_data
from src.data.data_structures import ExpData

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _PROJECT_ROOT / "configs"


def run_preprocessing(cfg: DictConfig) -> ExpData:
    """
    Runs layers 1 and 2 of the data pipeline.

    Layer 1 (cfg.data only)               : load CSV, clean, subset, build RawTimeSeries
    Layer 2 (cfg.data + cfg.experiments)  : split train/forecast, scale y and t

    Returns ExpData containing training window, forecast window, scalers,
    t_scale, N_scaled, and the raw series — everything needed to rebuild a
    model skeleton for weight loading.
    """
    raw, dates = load_preprocess(cfg.data)
    exp_data = build_exp_data(cfg, raw, dates)
    return exp_data


def load_dataset(
    data: str = "covid_counts_max",
    experiments: str = "forecast",
    overrides: list[str] | None = None,
) -> ExpData:
    """
    Hydra-free convenience loader for notebooks and scripts.

    Reads YAML configs directly by name — no Hydra app required.

    Args:
        data:        Name of a file in configs/data/ (without .yaml).
        experiments: Name of a file in configs/experiments/ (without .yaml).
        overrides:   Optional dotlist overrides, e.g. ["experiments.train_end=50"].
    """
    data_cfg = OmegaConf.load(_CONFIGS / "data" / f"{data}.yaml")
    exp_cfg  = OmegaConf.load(_CONFIGS / "experiments" / f"{experiments}.yaml")
    data_cfg.path = str(_PROJECT_ROOT / data_cfg.path)
    cfg: DictConfig = OmegaConf.create({"data": data_cfg, "experiments": exp_cfg})
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return run_preprocessing(cfg)
