"""
Creates dataclasses for the compression of passing arguements.
This keeps the logic of runtime parameters & model parameters separate and clear
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import jax.numpy as jnp
from jaxtyping import Array, Float, Int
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

    The ODE is solved on a regular grid (grid_ts) and the predictions are read off at
    each observation's grid position. Observation times can be irregular (e.g. WW
    sampled Mon/Tue/Wed), the grid is not.

    Fields:
        ts        - observation times, model time (days / t_scale)
        y         - observations, scaled
        grid_ts   - regular solver grid, model time; starts at the first training
                    observation, where z0 sits
        obs_start - grid position where each observation's window starts
                    (= obs_end for point observations)
        obs_end   - grid position of each observation: grid_ts[obs_end] == ts
    """
    ts: Float[Array, "T"]
    y: Float[Array, "T"]
    grid_ts: Float[Array, "G"]
    obs_start: Int[Array, "T"]
    obs_end: Int[Array, "T"]


def make_series_data(ts_raw: np.ndarray,
                     y: np.ndarray,
                     t0_raw: float,
                     grid_step: float,
                     t_scale: float,
                     ) -> SeriesData:
    """
    Builds a SeriesData window: the observations plus the solver grid they sit on.

    The grid runs from t0_raw to the last observation in steps of grid_step. Every
    observation time must lie on it. Built with numpy, outside jit, from the raw
    (unscaled) times, so the grid positions are exact integers.

    Args:
        ts_raw    - observation times of this window, raw units (days)
        y         - observations of this window, scaled
        t0_raw    - start of the grid, raw units: the first training observation
        grid_step - grid spacing, raw units (days)
        t_scale   - time scale, model time = raw time / t_scale

    Returns:
        series - SeriesData with ts, y, grid_ts, obs_start, obs_end

    Example:
        ts_raw = [0, 1, 2, 7, 8, 9], t0_raw = 0, grid_step = 1
        -> obs_end = [0, 1, 2, 7, 8, 9], grid days 0, 1, ..., 9 (10 points)
    """
    ts_raw = np.asarray(ts_raw, dtype=float)
    if ts_raw.size == 0:
        raise ValueError(
            "window has no observations (in forecast mode: training ends at the "
            "last data day, or horizon is 0)"
        )
    position = (ts_raw - float(t0_raw)) / float(grid_step)
    obs_end = np.round(position).astype(int)
    off_grid = ~np.isclose(position, obs_end, rtol=0, atol=1e-6)
    if np.any(off_grid) or np.any(obs_end < 0):
        raise ValueError(
            f"observation times must lie on the grid t0 + k * grid_step "
            f"(t0 = {t0_raw}, grid_step = {grid_step}); "
            f"off the grid or before t0: {ts_raw[off_grid | (obs_end < 0)]}"
        )

    grid_raw = float(t0_raw) + np.arange(obs_end[-1] + 1) * float(grid_step)

    return SeriesData(
        ts=jnp.asarray(ts_raw / t_scale),
        y=jnp.asarray(y),
        grid_ts=jnp.asarray(grid_raw / t_scale),
        obs_start=jnp.asarray(obs_end),       # point observations: window = one grid point
        obs_end=jnp.asarray(obs_end),
    )


def slice_window(window: SeriesData,
                 idx: slice) -> SeriesData:
    """
    The observations selected by idx, with the grid cut after the last one kept.

    The grid keeps its start (z0 stays where it is); only its end moves.

    Args:
        window - SeriesData to slice
        idx    - slice over the observations, e.g. slice(0, n) for the first n

    Returns:
        sliced - SeriesData with the selected observations and the shortened grid
    """
    obs_end = window.obs_end[idx]
    last = int(obs_end[-1])
    return SeriesData(
        ts=window.ts[idx],
        y=window.y[idx],
        grid_ts=window.grid_ts[: last + 1],
        obs_start=window.obs_start[idx],
        obs_end=obs_end,
    )



#-----------------------------------
# Preprocessing layer 2
#------------------------------------
# input: RawTimeSeries
# decide mode : forecast    v     holdout (%)
# #           :  {---[ttt...ttt] ffff -----}   v   {  [] / xxxx }
# construct training window  [tttt]
# construct forecast window   ffff
# Return ExpData ;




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

    @property
    def full_mask(self) -> np.ndarray:
        train_mask = self.split_meta.train_mask
        forecast_mask = self.split_meta.forecast_mask
        return train_mask | forecast_mask
