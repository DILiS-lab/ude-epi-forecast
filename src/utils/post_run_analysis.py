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
from src.models.model_utils.prediction_maps import (
    NegBinNoise, LogNormalNoise, HeteroscedasticNoise, HeteroscedasticReadout,
)


def _noise_std(predictor: Any,
                    mean_model: np.ndarray,
                    noise: Any,
                    target_scaler: Any,
                    ) -> np.ndarray:
    """
    Standard deviation of the observations per time point, from the noise model of this
    one run (the scatter of the data around the mean). Not the full predictive std of a
    seed ensemble, which also adds the spread of the member means.
    Each noise model has its own formula, so this branches on the predictor, not on
    "the prediction is a tuple" (that read log_r / log_sigma as log_var before).

    Returns:
        std_model - std per time point, in the same units as mean_model

    Args:
        predictor     - the model's prediction map (model.predictor)
        mean_model    - predicted mean, de-scaled to model units
        noise         - second output of the predictor: log_r, log_sigma or log_var
                        (raises TypeError for a predictor with no formula here)
        target_scaler - scaler of the observations; max_val de-scales log_var (A5: only
                        right for MaxScaler / identity)
    """
    if isinstance(predictor, (NegBinNoise, LogNormalNoise)):
        return predictor.std(np.asarray(mean_model))
    if isinstance(predictor, (HeteroscedasticNoise, HeteroscedasticReadout)):
        # noise is log_var in scaled units
        return (np.sqrt(np.exp(np.asarray(noise)))
                * float(getattr(target_scaler, "max_val", 1.0)))
    # strict on purpose: reading an unknown noise parameter as log_var gave wrong bands
    raise TypeError(
        f"no band formula for {type(predictor).__name__}; add it to _noise_std")


def build_run_analysis(cfg: DictConfig,
                       exp_data: ExpData,
                       model: Any,
                       ) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Builds and calculates analysis on the trained model
    ExpData.full_window defines the train+forecast window
    full window is in general smaller than the dataset

    Returns:
        analysis    - local results for plotting and saving: metrics, ts_raw, y_raw,
                      preds_raw, preds_std_raw (noise models only), compartments_raw,
                      corrections (UDE only), plus col, ts_forecast_raw and sol
        wandb_store - the same metrics and arrays plus parameter counts
                      (model/trainable, model/prior_trainable, model/nn_trainable)

    Args:
        cfg      - full run config (data block for units, column name)
        exp_data - data container: full_window, masks, raw data, target_scaler
        model    - trained model; its predictor decides whether preds_std_raw exists
    """
    #------------------------------------------------------#
    # Solve trained model

    # Solve on full scaled data window (train+forecast)
    # analysis and storage should be raw not scaled
    #------------------------------------------------------#
    target_scaler = exp_data.target_scaler
    full_input = exp_data.full_window


    sol = model.solve(model_input=full_input)
    raw_pred = model.prediction(sol.ts, sol.ys)

    # UQ branch: noise maps return (mean, noise parameter); each noise model has its
    # own spread formula, so branch on the map, not on "it is a tuple"
    if isinstance(raw_pred, tuple):
        mean_pred, noise = raw_pred
        mean_model = target_scaler.inverse_transform(np.asarray(mean_pred))
        preds_raw = _to_observations_units(mean_model, cfg.data)
        std_model = _noise_std(model.predictor, mean_model, noise, target_scaler)
        preds_std_raw = _to_observations_units(std_model, cfg.data)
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
    }

    common.update({
        "ts_raw": exp_data.raw.ts_raw[full_mask],
        "y_raw": obs_full,
        "preds_raw": preds_raw,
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
