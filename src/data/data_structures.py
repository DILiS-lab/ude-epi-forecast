"""
Creates dataclasses for the compression of passing arguements.
This keeps the logic of runtime parameters & model parameters separate and clear
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from jaxtyping import Array, Float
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



class SeriesData(eqx.Module):
    """
    A time window of observations: the base container passed to all models.
    """
    ts: Float[Array, "T"]
    y: Float[Array, "T"]





def slice_window(window: SeriesData,
                 idx: slice) -> SeriesData:
    """
    """
    return SeriesData(
        ts=window.ts[idx],
        y=window.y[idx],
    )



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
    split_meta: SplittingStruct
    raw: RawTimeSeries
    target_scaler: DataScaler
    t_scale: float
    N_scaled: float = eqx.field(static=True)
    dates: Optional[np.ndarray] = None

    @property
    def full_mask(self) -> np.ndarray:
        train_mask = self.split_meta.train_mask
        forecast_mask = self.split_meta.forecast_mask
        return train_mask | forecast_mask

    @property
    def dates_full(self) -> np.ndarray | None:
        if self.dates is None:
            return None
        return self.dates[self.full_mask]

    @property
    def split_date(self) -> str | None:
        if self.dates is None:
            return None
        return str(self.dates[self.split_meta.train_mask][-1])
