"""
For NODE & UDE & NSDE the time series goes into the model
For NCDEs the series gets interpolated by a control object, which enters the model
"""
from __future__ import annotations
from typing import Any
from omegaconf import DictConfig
import jax.numpy as jnp
import diffrax as dfx
import equinox as eqx
from src.data.data_structures import SeriesData

class CDEData(SeriesData):
    """
    model input data for NCDE
    """
    coeffs: Any
    control: Any
    control_type: str = eqx.field(static=True)
    xs: Any | None = None
    include_time_channel: bool = eqx.field(static=True, default=True)


def build_ncde_input(data: SeriesData,
                     control_cfg: DictConfig) -> CDEData:
    """
    Build continuous control path X(t)

    Pipeline:
    data = (t_i, y_i)
    -> channels  build xs = (ts, xs)
    -> coeffs  := interpolation(ts, xs)
    -> control  := interpolation(ts, coeffs)

    Returns control: X(t), with methods

    Want  time as an explicit dimension
    https://arxiv.org/pdf/2106.11028
    """
    ts = jnp.asarray(data.ts)
    y = jnp.asarray(data.y)

    if y.ndim == 1:
        y = y[:, None]

    # dim(xs) =  ( length(ts) , NumControlChannels )
    xs = jnp.concatenate([ts[:, None], y], axis=1)
    control_type = str(control_cfg.type).lower()

    # coeffs
    if control_type == "hermite":
        # smooth cubic, standard
        coeffs = dfx.backward_hermite_coefficients(ts, xs)
        control = dfx.CubicInterpolation(ts, coeffs)
    elif control_type == "linear":
        coeffs = None
        control = dfx.LinearInterpolation(ts, xs)
    elif control_type == "rectilinear":
        # causal
        ts_rect, xs_rect = dfx.rectilinear_interpolation(ts, xs)
        coeffs = None
        control = dfx.LinearInterpolation(ts_rect, xs_rect)
    else:
        raise ValueError(f"Unknown control: {control_type}")

    cde_data = CDEData(
        ts=data.ts,
        y=data.y,
        xs=xs,
        coeffs=coeffs,
        control=control,
        control_type=control_type,
    )
    return cde_data


def build_model_data(cfg: DictConfig,
                     data: SeriesData,
                     phase: str,)->SeriesData:
    """
    The family of the diff eq is determined by string in cfg
    """
    if cfg.architecture.family.lower() == "ncde" and phase == "train":
        return build_ncde_input(data, cfg.architecture.train_control)

    return data
