"""
Module to collect preprocessing functions
utilises pandas to act on large datasets

Preprocessing pipeline

1) load data
2) pull metadata
3) construct observation space e.g. fractions of population or population counts
4) store in classes
"""
from __future__ import annotations
from typing import Literal, Any, Optional
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from src.data.data_structures import RawTimeSeries,  DatasetMetaData
# pylint: disable=invalid-name

def load_and_preprocess(data_cfg: DictConfig,
                        ) -> tuple[RawTimeSeries, DatasetMetaData]:
    """
    Wrapper for preprocessing orchestrator
       modelling_space =  y_scaler ( observation_space )
       observation_space : counts # counts versus fractions
    """
    ### load dataframe
    df = pd.read_csv(data_cfg.path)
    df = df.assign(dataset_idx=np.arange(len(df)))
    tsd, meta = preprocessing_orchestrator(data_cfg, df)
    return tsd, meta


def preprocessing_orchestrator(
                        data_cfg: DictConfig,
                        df: pd.DataFrame,
                        ) -> tuple[RawTimeSeries,DatasetMetaData]:
    """
    Orchestrator for branching possibilities in dataset, modelling, scaling choices
       modelling_space =  y_scaler ( observation_space )
       observation_space : counts # counts versus fractions
    """
    col = str(data_cfg.col)   # e.g. " new_cases "
    time_col = getattr(data_cfg.time, "time_col", getattr(data_cfg.time, "date_col", None))
    time_kind = str(getattr(data_cfg.time, "kind", "date")).lower()



    # config consistency checks
    _data_config_check(data_cfg, df)


    # Take a subset of dataset
    df, start, end = _dataset_subset(data_cfg, df)
    start = _normalize_time_value(data_cfg, start)
    end  = _normalize_time_value(data_cfg, end)


    ### clean by dropping *(for now)
    df_clean = _dataframe_cleaning(data_cfg, df)
    dates = df_clean[time_col].to_numpy()
    if time_kind in ("date", "dates"):
        dates = pd.to_datetime(dates).to_numpy(dtype="datetime64[ns]")
    # array([start_date, ..., end_date])


    ### build raw time series : y and t
    y_series, ts_raw = _build_raw_series(df_clean,
                                         col,
                                         time_col,
                                         time_kind)



    ### convert observation_space ( counts versus fractions)
    if data_cfg.modelling_space.observation_space == "fractions":
        # observation space ( goes into model )
        N = float(data_cfg.population)
        y_model = _convert_to_fractions(y_series, N)
    else:
        y_model = y_series


    tsd = RawTimeSeries(
        ts_raw = np.asarray(ts_raw),
        # observed data
        y_raw = np.asarray(y_series),
        y_model = np.asarray(y_model),
        )

    meta = DatasetMetaData(
        dates = dates,
        col = str(col),
        dataset_start = start,
        dataset_end = end
        )

    return tsd, meta





def _dataset_subset(data_cfg: DictConfig,
                    df: pd.DataFrame,
                    )-> tuple[pd.DataFrame, Optional[Any], Optional[Any]]:
    """
    filter the dataframe by a fixed window dictated by config
    not training window
    """
    window_cfg = getattr(data_cfg, "window", None)
    if window_cfg is None:
        return df.copy(), None, None


    time_col = data_cfg.time.time_col
    time_kind = str(data_cfg.time.kind).strip().lower()
    start = window_cfg.start_date
    end   = window_cfg.end_date

    if time_kind == "dates":
        # Convert the dataframe column and the chosen window boundaries to datetimes
        # so comparisons are type-safe and consistent.
        time_values = pd.to_datetime(df[time_col], errors="raise")
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
    elif time_kind in ["index", "numeric"]:
        try:
            time_values = pd.to_numeric(df[time_col], errors="raise")
            start = float(start)
            end = float(end)
        except (ValueError, TypeError):
            # time_col holds date strings but time_kind is index/numeric.
            # Filter by dates, return row-index bounds so downstream code stays consistent.
            time_values = pd.to_datetime(df[time_col], errors="raise")
            mask = (time_values >= pd.to_datetime(start)) & (time_values <= pd.to_datetime(end))
            df_win = df.loc[mask].copy()
            if len(df_win) < 2:
                raise ValueError("Dataframe has less than two rows")
            return df_win, 0.0, float(len(df_win) - 1)
    else:
        raise ValueError(f"Unknown time.kind: {time_kind}")

    # & is elementwise AND
    # build array of true/false
    mask = (time_values >= start) & (time_values <= end)
    # Keep only the rows inside the closed interval [start, end]
    df_win = df.loc[mask].copy()
    if len(df_win) < 2 :
        raise ValueError("Dataframe has less than two rows")
    return df_win, start, end





def _data_config_check(data_cfg: DictConfig,
                       df: pd.DataFrame) -> None:
    # consistency checks on config file
    col = data_cfg.col
    time_col = data_cfg.time.time_col

    if col not in df.columns:
        raise KeyError(f"Observation column not in dataset {col}")

    if time_col not in df.columns:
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



def _build_raw_series(df: pd.DataFrame,
                      col: str,
                      time_col: str,
                      time_kind: Literal["date", "numeric", "index"],
                      )->tuple[np.ndarray, np.ndarray]:
    """
    There are three types of time data
    this script should work with irregularly spaced data
    """
    y_raw_np = df[col].to_numpy(dtype=float)
    time_kind = time_kind.lower()

    if time_kind in ("date", "dates"):
        # e.g. 1/12/2025
        # need to convert to pandas datetimes
        # raises error if any row can not be converted into this format
        time_vals = pd.to_datetime(df[time_col], errors="raise")

        # converts to numpy datetimes array
        time_raw_np = time_vals.to_numpy(dtype="datetime64[ns]")

        t0 = time_raw_np[0] # datetime64 type
        ts_raw_np = ((time_raw_np - t0) / np.timedelta64(1, "D")).astype(float)

    elif time_kind == "numeric":
        time_vals = pd.to_numeric(df[time_col], errors="raise")
        ts_raw_np = time_vals.to_numpy(dtype=float)

    elif time_kind == "index":
        T = int(len(df))
        ts_raw_np = np.arange(T, dtype=float)

    else:
        raise ValueError(f"Unknown time_kind: {time_kind}")

    if y_raw_np.shape[0] != ts_raw_np.shape[0]:
        raise ValueError("Observation and time lengths do not match")

    return y_raw_np, ts_raw_np




def _convert_time_bounds(time_kind, start, end):
    if time_kind in ("date", "dates"):
        start = pd.to_datetime(start)
        end   = pd.to_datetime(end)
    elif time_kind in ("numeric", "index"):
        start = float(start)
        end   = float(end)
    else:
        raise ValueError(...)
    return start, end




def _dataframe_cleaning(data_cfg: DictConfig, df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic dataframe cleaning
    """
    # missing data policy - via hydra / factory
    col = data_cfg.col
    time_col = data_cfg.time.time_col

    # if covid data set clear empty column
    if data_cfg.path == "data/covid/small_covid_data.csv":
        df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # sort
    df = df.sort_values(time_col)

    ### currently just drop
    # generalise to interpolation etc
    df = df.dropna(subset = [col]).copy()
    if len(df) < int(2):
        raise ValueError("Window too small after cleaning")

    return df



def _convert_to_fractions(y: np.ndarray, population: float) -> np.ndarray:
    if population is None or population <= 0.0:
        raise ValueError("Population must be greater than zero for fractions of population modelling ")
    y_frac = y / float(population)
    return  np.asarray(y_frac)




def _normalize_time_value(data_cfg, value):
    time_kind = str(data_cfg.time.kind).lower()

    if time_kind in ("date", "dates"):
        return np.datetime64(pd.to_datetime(value, dayfirst=False))
    elif time_kind in ("numeric", "index"):
        return float(value)
    else:
        raise ValueError(...)
