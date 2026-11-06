"""
Module to collect preprocessing functions
utilises pandas to act on large datasets

1) load data
2) pull metadata
3) construct observation space e.g. fractions of population or population counts
4) store in classes

Time is index-based only. A dataset supplies time either as
  (a) an integer `time.time_col` column, or
  (b) the DataFrame row index, when `time.time_col` is null/absent.
There is no calendar-date handling.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from src.data.data_structures import RawTimeSeries
# pylint: disable=invalid-name


def _get_time_col(data_cfg: DictConfig) -> Optional[str]:
    """Configured integer time column, or None to use the row index."""
    time_col = getattr(data_cfg.time, "time_col", None)
    return None if time_col in (None, "", "null") else str(time_col)


def load_preprocess(data_cfg: DictConfig) -> RawTimeSeries:
    """
    Load and preprocess a dataset from config, returning a RawTimeSeries.

    The time axis `ts_raw` is the integer `time_col` values when a `time_col` is
    given, otherwise the (0-based) row index of the cleaned/windowed dataframe.
    """
    col = str(data_cfg.col)
    time_col = _get_time_col(data_cfg)

    df = pd.read_csv(data_cfg.path)

    _data_config_check(data_cfg, df)

    df = _dataframe_cleaning(data_cfg, df)

    # time axis before windowing so absolute positions/values are preserved
    if time_col is not None:
        t_axis = pd.to_numeric(df[time_col], errors="raise").to_numpy(dtype=float)
    else:
        # t_axis = np.arange(len(df), dtype=float)
        t_axis = df.index.to_numpy(dtype=float)

    mask = _window_mask(data_cfg, t_axis)
    ts_raw = t_axis[mask]
    y_series = df[col].to_numpy(dtype=float)[mask]
    if ts_raw.shape[0] < 2:
        raise ValueError("Dataframe has less than two rows after windowing")

    if data_cfg.modelling_space.observation_space == "fractions":
        N = float(data_cfg.population)
        y_model = _convert_to_fractions(y_series, N)
    else:
        y_model = y_series

    return RawTimeSeries(
        ts_raw=np.asarray(ts_raw),
        y_raw=np.asarray(y_series),
        y_model=np.asarray(y_model),
    )


def _window_mask(data_cfg: DictConfig, t_axis: np.ndarray) -> np.ndarray:
    """
    Boolean mask selecting the fixed dataset window [start, end] on the time axis.
    This is a window on the dataset, not the train/forecast split. Returns all-True
    when no `window` is configured.
    """
    window_cfg = getattr(data_cfg, "window", None)
    if window_cfg is None:
        return np.ones_like(t_axis, dtype=bool)

    start = float(window_cfg.start)
    end = float(window_cfg.end)
    return (t_axis >= start) & (t_axis <= end)


def _data_config_check(data_cfg: DictConfig,
                       df: pd.DataFrame) -> None:
    # consistency checks on config file
    col = data_cfg.col
    time_col = _get_time_col(data_cfg)

    if col not in df.columns:
        raise KeyError(f"Observation column not in dataset {col}")

    if time_col is not None and time_col not in df.columns:
        raise KeyError(f"Time column not in dataset {time_col}")

    if (
        data_cfg.modelling_space.observation_space == "fractions"
        and getattr(data_cfg.modelling_space, "population", None) is None
    ):
        raise ValueError(
            "Fractions observation_space requires `population` in config."
        )

    chosen_observation = df[col]
    if len(chosen_observation) < int(2):
        raise ValueError("Chosen observation has less than two entries")


def _dataframe_cleaning(data_cfg: DictConfig, df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic dataframe cleaning
    """
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # sort by the integer time column when one is given; row-index datasets keep
    # their CSV order
    time_col = _get_time_col(data_cfg)
    if time_col is not None:
        df = df.sort_values(time_col)

    ### currently just drop
    # generalise to interpolation etc
    df = df.dropna(subset=[data_cfg.col]).copy()
    if len(df) < int(2):
        raise ValueError("Window too small after cleaning")

    return df


def _convert_to_fractions(y: np.ndarray, population: float) -> np.ndarray:
    if population is None or population <= 0.0:
        raise ValueError("Population must be greater than zero for fractions of population modelling ")
    y_frac = y / float(population)
    return np.asarray(y_frac)



def _to_observations_units(y_model : np.ndarray , data_cfg: DictConfig) -> np.ndarray:
    """
    inverse observation mapping
    if chosen to work in fractions maps back to observed data
    """
    y =  np.asarray(y_model)
    if str(data_cfg.modelling_space.observation_space).lower() == "fractions":
        return y * float(data_cfg.population)
    return y