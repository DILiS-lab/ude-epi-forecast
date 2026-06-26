"""
Creates dataclasses for the compression of passing arguements.
This keeps the logic of runtime parameters & model parameters separate and clear
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
from jaxtyping import Array, Float
import jax.numpy as jnp
import equinox as eqx
from src.data.data_scalings import DataScaler

#--------------------------------#
# Preprocessing layer 1
#--------------------------------#
# input : config
# load data
# clean data ( remove NaN)
# sort data
# optional -subset of dataset
# optional -map to fraction = counts / (population = N )
#
# Return : raw (ti, yi)

@dataclass(frozen=True)
class RawTimeSeries():
    """
    Class for the general time series arising from datasets
    """
    ts_raw  : np.ndarray
    y_raw   : np.ndarray   # observations from dataset
    y_model : np.ndarray   # counts or fractions



@dataclass(frozen=True)
class DatasetMetaData():
    """
    Metadata of data set
    May take a subset of the dataset e.g. {....}
    """
    col: str = ""  # str for chosen observation - pandas col label
    dates: Optional[np.ndarray] = None
    t0: Optional[Any] = None
    dataset_start : Optional[Any] = None  # dataset subset - window
    dataset_end   : Optional[Any] = None   # dataset subset






#-----------------------------------
# Preprocessing layer 2
#------------------------------------
# input: RawTimeSeries
# decide mode : forecast    v     holdout (%)
# #           :  {---[ooo...ooo] xxxxx -----}   v   {  [oooooo] / xxxx }
# construct training window  [oooo]
# construct forecast window   xxxxx
# Return ExpData ;
# (scaled training data, forecasting data, scaler, mask, y_scale, t_scale)



@dataclass
class SplittingStruct:
    """
    boundaries betweeen dataset
    """
    n_train: int
    n_forecast: int
    train_mask: np.ndarray # boolea
    forecast_mask : np.ndarray


    @property
    def train_slice(self)->slice:
        return slice(0,self.n_train) # starting from 0 = dataset start

    @property
    def forecast_slice(self)->slice:
        fore_slice = slice(self.n_train , self.n_train + self.n_forecast)
        return fore_slice


@dataclass
class ExpData:
    """
    This is the central storing object for layer 1 + 2
    gives split, prepared data to enter training & forecasting & plotting
    """
    training: SeriesData
    forecast: SeriesData
    full_window: SeriesData
    data_meta: DatasetMetaData
    split_meta: SplittingStruct
    raw: RawTimeSeries
    target_scaler: DataScaler
    y_scale: float
    t_scale: float
    N_scaled: float = eqx.field(static=True) # ignore fully for autograd

    @property
    def full_mask(self) -> np.ndarray:
        """
        Useful in analysis
        """
        train_mask = self.split_meta.train_mask
        forecast_mask = self.split_meta.forecast_mask
        full_mask = train_mask | forecast_mask
        return full_mask

    @property
    def dates_full(self) -> np.ndarray | None:
        """
        useful for logging
        """
        if self.data_meta.dates is None:
            return None
        return self.data_meta.dates[self.full_mask]

    @property
    def split_date(self) -> str | None:
        """
        useful for logging
        """
        if self.data_meta.dates is None:
            return None
        split_date = str(
            self.data_meta.dates[self.split_meta.train_mask][-1]
            )
        return split_date







class SeriesData(eqx.Module):
    """
    A time window of observations: the base container passed to all models.
    """
    ts: Float[Array, "T"]
    y: Float[Array, "T"]


def merge_windows(w1: SeriesData, w2: SeriesData) -> SeriesData:
    ts_tot = jnp.concatenate([w1.ts, w2.ts])
    y_tot  = jnp.concatenate([w1.y,  w2.y])
    return SeriesData(ts=ts_tot, y=y_tot)



#--------------------------------------#
# Utilities
#--------------------------------------#

class Tee:
    """
    Mirrors writes to two streams simultaneously — used to log stdout/stderr
    to a file while keeping terminal output intact.
    """
    def __init__(self, original, log_file):
        self._original = original
        self._log_file = log_file

    def write(self, msg):
        self._original.write(msg)
        self._log_file.write(msg)

    def flush(self):
        self._original.flush()
        self._log_file.flush()

    def __getattr__(self, attr):
        return getattr(self._original, attr)
