"""
Module to calculate useful quantities after training the model

1) solve the trained model
2) Infection peak on forecasting and trained
3) counts the number of trainable parameters
4) stores useful quantities into dictionaries
"""

# pylint: disable=trailing-whitespace
# pylint: disable=wrong-import-position   # order of imports
# pylint: disable=unused-import   # unused imports
# pylint: disable=wrong-import-order   # 3rd party lib

from __future__ import annotations
from typing import Any
from omegaconf import DictConfig
import numpy as np

# local imports
from src.utils.printing_reporting import count_parameters
from src.data.data_structures import ExpData
from src.data.preprocess import _to_observations_units


def build_run_analysis(cfg: DictConfig,
                       exp_data: ExpData,
                       model: Any,
                       ) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Builds and calculates analysis on the trained model
    ExpData.full_window defines the train+forecast window
    full window is in general smaller than the dataset

    The model is solved on the full window's grid. Predictions for metrics are read off
    at the observation days (model.predict_obs, the same function training uses);
    compartments, corrections and the per-day prediction stay on the grid for plotting.

    Args:
        cfg      - full config
        exp_data - ExpData from build_exp_data
        model    - trained model

    Returns:
        analysis    - dict for plotting and local saving; observation-day arrays against
                      ts_raw, grid arrays (compartments_raw, correction_traj,
                      base_values_traj, preds_grid_raw) against grid_ts_raw
        wandb_store - same metrics plus parameter counts, for Weights and Biases
    """
    #------------------------------------------------------#
    # Solve trained model

    # Solve on full scaled data window (train+forecast)
    # analysis and storage should be raw not scaled
    #------------------------------------------------------#
    target_scaler = exp_data.target_scaler
    full_input = exp_data.full_window


    sol = model.solve(model_input=full_input)                  # on the grid
    # prediction map once on the whole grid; predict_obs only picks the observation days
    raw_pred_grid = model.prediction(sol.ts, sol.ys)           # every grid day
    raw_pred = model.predict_obs(raw_pred_grid, full_input)    # at the observation days
    if isinstance(raw_pred_grid, tuple):
        raw_pred_grid = raw_pred_grid[0]                       # UQ: plot the mean
    preds_grid_raw = _to_observations_units(
        target_scaler.inverse_transform(np.asarray(raw_pred_grid)), cfg.data
    )
    grid_ts_raw = np.asarray(sol.ts) * exp_data.t_scale         # grid in days

    # UQ branch: ProbabilisticReadout returns (mean, log_var)
    if isinstance(raw_pred, tuple):
        mean_pred, log_var = raw_pred
        preds_raw = _to_observations_units(
            target_scaler.inverse_transform(np.asarray(mean_pred)), cfg.data
        )
        preds_std_raw = _to_observations_units(
            np.sqrt(np.exp(np.asarray(log_var)))
            * float(getattr(target_scaler, "max_val", 1.0)),
            cfg.data,
        )
    else:
        preds_raw = _to_observations_units(
            target_scaler.inverse_transform(np.asarray(raw_pred)), cfg.data
        )
        preds_std_raw = None





    #------------------------------------------------------#
    # Data subdivision
    # must be redone because we want unscaled data
    # masks for subsets, due to NCDE
    #------------------------------------------------------#
    forecast_mask = exp_data.split_meta.forecast_mask
    full_mask = exp_data.full_mask    # (n_tot, )

    # full data
    obs_raw  = np.asarray(exp_data.raw.y_raw)  # (n_tot, )
    obs_full = obs_raw[exp_data.full_mask]

    # raw data on the training data window
    n_train = exp_data.split_meta.n_train
    obs_train  = obs_full[:n_train]
    pred_train = preds_raw[:n_train]

    # forecast data
    n_fore = exp_data.split_meta.n_forecast
    pred_fore = preds_raw[n_train:n_train+n_fore]
    obs_fore  = obs_full[n_train:n_train+n_fore]
    ts_fore_raw = np.asarray(
                    exp_data.raw.ts_raw[forecast_mask]
                            )




    #-----------------------------------------------------#
    # Peak detection on each window
    #-----------------------------------------------------#
    peak_train = peak_detection(obs_train,
                                pred_train,
                                prefix="train_peak")
    peak_forec = peak_detection(obs_fore,
                                pred_fore,
                                prefix="forecast_peak")
    peak_detect_acc = {**peak_train, **peak_forec}


    #-----------------------------------------------------#
    # Scaler measures on;
    # 1) training window
    # 2) forecast/extrapolation window
    #-----------------------------------------------------#
    train_eval = scaler_performance(obs_train,
                                    pred_train,
                                    prefix="train",)

    r2 = r2_coefficient_of_determination(obs_train, pred_train)

    forecast_eval = scaler_performance(obs_fore,
                                       pred_fore,
                                       prefix="forecast",)

    generalisation = {
        f"generalisation/{metric}":
        train_eval[f"train/{metric}"] / (forecast_eval[f"forecast/{metric}"] +
                                         1e-10)
        for metric in ("mse", "mae", "rmse", "rel_rmse")
    }




    #----------------------------------------------------#
    # Time metadata
    #----------------------------------------------------#
    forecast_end = exp_data.forecast.ts[-1]*exp_data.t_scale
    split_time = exp_data.training.ts[-1]*exp_data.t_scale

    #----------------------------------------------------#
    # Trainable parameter counting
    #----------------------------------------------------#
    n_param = count_parameters(model)
    n_param_nn = 0
    n_param_prior = 0
    if hasattr(model, "nn_raw"):
        n_param_nn = count_parameters(model.nn_raw)
    if hasattr(model, "prior"):
        n_param_prior = count_parameters(model.prior)


    #----------------------------------------------------#
    # Length of training & forecast windows
    #----------------------------------------------------#
    window_meta = window_metadata(exp_data)


    #----------------------------------------------------#
    # Results and Analysis are stored in dictionaries
    # there are two stores;
    # 1) local on the machine
    # 2) sent to Weights and Biases
    #----------------------------------------------------#
    common = {
        **peak_detect_acc,
        **train_eval,
        **forecast_eval,
        **generalisation,
        **window_meta,
        "num_train": n_train,
        "num_forecast": n_fore,
        "meta/split_index": int(n_train - 1),
        "time/forecast_end": float(forecast_end),
        "time/split_time": float(split_time),
        "train/r2" : r2,
    }

    common.update({
        "ts_raw": exp_data.raw.ts_raw[full_mask],
        "y_raw": obs_full,
        "preds_raw": preds_raw,
        "grid_ts_raw": grid_ts_raw,
        "preds_grid_raw": preds_grid_raw,
        "compartments_raw": _to_observations_units(
            target_scaler.inverse_transform(np.asarray(sol.ys)), cfg.data
            ),
    })
    if preds_std_raw is not None:
        common["preds_std_raw"] = np.asarray(preds_std_raw)
    if hasattr(model, "evaluate_correction") and getattr(model, "active_idx", ()):
        common["correction_traj"] = np.asarray(
            model.evaluate_correction(sol.ts, sol.ys)
        )
        common["correction_active_idx"] = np.asarray(model.active_idx)
    if hasattr(model, "evaluate_base_values") and getattr(model, "active_idx", ()):
        common["base_values_traj"] = np.asarray(
            model.evaluate_base_values(sol.ts, sol.ys)
        )
        common["correction_labels"] = np.array(model.correction_labels)

    # mutation on common if MaxScaler was used on the data space
    if hasattr(exp_data.target_scaler, "max_val"):
        common["y_scale"] = float(exp_data.target_scaler.max_val)


    #----------------------------------------------------#
    # Stored on Weights and Biases
    #----------------------------------------------------#
    wandb_store = {**common,
                    "model/trainable": n_param,
                    "model/prior_trainable": n_param_prior,
                    "model/nn_trainable": n_param_nn,
                }


    #----------------------------------------------------#
    # Stored locally (goes to plotting, local save)
    #----------------------------------------------------#
    analysis = {**common, "col": cfg.data.col}
    analysis.update({
        "ts_forecast_raw": ts_fore_raw,
        "sol": sol,
    })



    return analysis, wandb_store








def scaler_performance(obs: np.ndarray,
                         pred: np.ndarray,
                         prefix: str,
                         )->dict[str,float]:
    """
    Forecast-window error metrics in observation space.
    """
    mse  = np.mean((pred - obs)**2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(pred - obs))
    rel_rmse = rmse / (np.mean(obs) + 1e-10)

    scaler_eval = {
        f"{prefix}/mse"  : float(mse),
        f"{prefix}/mae"  : float(mae),
        f"{prefix}/rmse" : float(rmse),
        f"{prefix}/rel_rmse" : float(rel_rmse),
    }
    return scaler_eval

def r2_coefficient_of_determination(obs: np.ndarray,
                        pred: np.ndarray,)-> float:
    """
    1 = perfect fit <-> pred=obs
    0 <->  pred = mean(obs)
    <0 - worse than predicting the mean

    Returns
        r2 - R^2 of pred against obs
    Args
        obs - observed data
        pred - predicted values
    """
    mse  = np.mean((pred - obs)**2)
    r2 = 1.0 - mse / np.var(obs)
    return r2



def peak_detection(y_raw: np.ndarray,
                   preds: np.ndarray,
                   prefix: str = "peak",
                   )->dict[str,float]:
    """
    Compares chosen data column's peak in observed data and our prediction
    inputs must be raw
    For example this could be new_cases or hospital admissions
    """
    obs_idx   = int(np.argmax(y_raw))
    pred_idx  = int(np.argmax(preds))

    obs_peak  = float(y_raw[obs_idx])
    pred_peak = float(preds[pred_idx])

    peak_detect_acc = {
        f"{prefix}/obs_idx" : obs_idx,
        f"{prefix}/pred_idx": pred_idx,
        f"{prefix}/diff_idx": pred_idx - obs_idx,
        f"{prefix}/obs_mag" : obs_peak,
        f"{prefix}/pred_mag": pred_peak,
        f"{prefix}/diff_mag": pred_peak - obs_peak,
        f"{prefix}/rel_diff":
            (pred_peak - obs_peak) / (obs_peak + 1e-10),
    }
    return peak_detect_acc




def window_metadata(exp_data: ExpData)-> dict[str, Any]:
    """
    It can be interesting to compare the amount of data
    against the accuracy
    """
    t_scale = exp_data.t_scale
    train_len = (exp_data.training.ts[-1] - exp_data.training.ts[0]) * t_scale
    forecast_len = (exp_data.forecast.ts[-1] - exp_data.forecast.ts[0]) * t_scale
    window_meta = {
        "window/training_length": float(train_len),
        "window/forecast_length": float(forecast_len),
        "window/n_train":         exp_data.split_meta.n_train,
        "window/n_forecast":      exp_data.split_meta.n_forecast,
    }
    return window_meta
