"""
Top-level data pipeline entry point.

run_preprocessing() is the single function you need to reconstruct the full
data pipeline from a config.  It only reads cfg.data and cfg.experiments —
cfg.architecture and cfg.training are ignored.

Typical uses:
    - Model loading: build the skeleton before deserialising saved weights
    - Notebooks / analysis scripts: get exp_data without running a full experiment
    - Non-trainable baselines (ARIMA, foundation models): get exp_data for evaluation
"""
from __future__ import annotations
from omegaconf import DictConfig
from src.data.preprocess import load_and_preprocess
from src.data.experiment_setup import build_exp_data
from src.data.data_structures import ExpData


def run_preprocessing(cfg: DictConfig) -> ExpData:
    """
    Runs layers 1 and 2 of the data pipeline.

    Layer 1 (cfg.data only)               : load CSV, clean, subset, build RawTimeSeries
    Layer 2 (cfg.data + cfg.experiments)  : split train/forecast, scale y and t

    Returns ExpData containing training window, forecast window, scalers,
    t_scale, N_scaled, and the raw series — everything needed to rebuild a
    model skeleton for weight loading.
    """
    raw, metadata = load_and_preprocess(cfg.data)
    exp_data = build_exp_data(cfg, raw, metadata)
    return exp_data
