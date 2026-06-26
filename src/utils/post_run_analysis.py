"""
Module to calculate useful quantities after training the model

1) solve the trained model
2) diagnostics of trained model (norms on the final trajectory)
3) Infection peak on forecasting and trained
4) counts the number of trainable parameters
5) stores useful quantities into dictionaries
"""

# pylint: disable=trailing-whitespace
# pylint: disable=wrong-import-position   # order of imports
# pylint: disable=unused-import   # unused imports
# pylint: disable=wrong-import-order   # 3rd party lib

from __future__ import annotations
from typing import Any
from omegaconf import DictConfig
import jax
import jax.numpy as jnp
import numpy as np

# local imports
from src.data.model_input import build_model_data
from src.utils.printing_reporting import count_parameters
from src.data.data_structures import ExpData
from src.models.model_utils.model_diagnostics import (
    compute_diags as _compute_diags,
    forecast_node_diagnostics as _forecast_node_diagnostics,
)


def build_run_analysis(cfg: DictConfig,
                       exp_data: ExpData,
                       model: Any,
                       lightweight: bool = False,
                       ) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Builds and calculates analysis on the trained model
    ExpData.full_window defines the train+forecast window
    full window is in general smaller than the dataset
    """
    #------------------------------------------------------#
    # Solve trained model

    # Solve on full scaled data window (train+forecast)
    # analysis and storage should be raw not scaled
    #------------------------------------------------------#
    target_scaler = exp_data.target_scaler
    family = str(cfg.architecture.family).lower()


    if  family == "ncde":
        train_input = build_model_data(cfg,
                                       exp_data.training,
                                       phase = "train")
        forecast_input = build_model_data(cfg,
                                       exp_data.forecast,
                                       phase = "forecast")
        ## concatenated
        preds, sol = model.forecast(train_input=train_input, forecast_input=forecast_input)
        preds_raw = np.asarray(
            target_scaler.inverse_transform(
                preds))


    else:  # NODE
        full_input = build_model_data(
            cfg,
            exp_data.full_window,
            phase="analysis")


        sol = model.solve(model_input=full_input)
        raw_pred = model.prediction(sol.ts, sol.ys)

        # UQ branch: ProbabilisticReadout returns (mean, log_var)
        if isinstance(raw_pred, tuple):
            mean_pred, log_var = raw_pred
            preds_raw = np.asarray(target_scaler.inverse_transform(np.asarray(mean_pred)))
            preds_std_raw = np.sqrt(np.exp(np.asarray(log_var))) * float(
                getattr(target_scaler, "max_val", 1.0)
            )
        else:
            preds_raw = np.asarray(target_scaler.inverse_transform(np.asarray(raw_pred)))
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




    #------------------------------------------------------#
    # Diagnostics of trained model  (skipped in lightweight mode)
    #------------------------------------------------------#
    diagnostics = {} if lightweight else build_diagnostics(
            cfg=cfg,
            exp_data=exp_data,
            model=model,
            sol=sol,
            train_input=train_input if family == "ncde" else None,)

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
        "meta/split_date": exp_data.split_date,
        "time/forecast_end": float(forecast_end),
        "time/split_time": float(split_time),
    }

    if not lightweight:
        common.update({
            "ts_raw": exp_data.raw.ts_raw[full_mask],
            "y_raw": obs_full,
            "preds_raw": preds_raw,
            "compartments_raw": np.asarray(sol.ys) * model.N,
        })
        if preds_std_raw is not None:
            common["preds_std_raw"] = np.asarray(preds_std_raw)
        if hasattr(model, "evaluate_correction") and getattr(model, "active_idx", ()):
            common["correction_traj"] = np.asarray(
                model.evaluate_correction(sol.ts, sol.ys)
            )
            common["correction_active_idx"] = np.asarray(model.active_idx)

    # mutation on common if MaxScaler was used on the data space
    if hasattr(exp_data.target_scaler, "max_val"):
        common["y_scale"] = float(exp_data.target_scaler.max_val)

    # Beta trajectory: evaluate beta_model(t) across the full time window (skipped lightweight)
    if not lightweight:
        prior = getattr(model, "prior", None)
        beta_model_fn = getattr(prior, "beta_model", None) if prior is not None else None
        if beta_model_fn is not None:
            try:
                ts_scaled = np.asarray(sol.ts if hasattr(sol, "ts") else sol["ts"])
                common["beta_traj"] = np.asarray(
                    jax.vmap(beta_model_fn)(jnp.asarray(ts_scaled))
                )
            except Exception:  # pylint: disable=broad-except
                pass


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
    analysis = {**common, **diagnostics}
    if not lightweight:
        analysis.update({
            "ts_forecast_raw": ts_fore_raw,
            "col": exp_data.data_meta.col,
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




def build_diagnostics(*,
                cfg: DictConfig,
                exp_data: ExpData,
                model: Any,
                sol: Any,
                train_input: Any | None = None,
            ) -> dict[str, Any]:
    """
    Build model diagnostics.

    NODE/UDE:
        diagnostics over the full train+forecast solution.

    NCDE-NODE:
        split diagnostics:
            train window    : NCDE diagnostics using control signal
            forecast window : NODE diagnostics without control signal
    """
    family = str(cfg.architecture.family).lower()

    if family == "ncde":
        if train_input is None:
            train_input = build_model_data(
                cfg,
                exp_data.training,
                phase="train",
            )

        diags_train = _compute_diags(
            model,
            model_input=train_input,
            zs=sol["train_sol"].ys,
        )

        diags_fore = _forecast_node_diagnostics(
            model,
            ts=sol["forecast_sol"].ts,
            zs=sol["forecast_sol"].ys,
        )

        return {
            **{
                f"diagnostics_train/{k}": np.asarray(v)
                for k, v in diags_train.items()
            },
            **{
                f"diagnostics_forecast/{k}": np.asarray(v)
                for k, v in diags_fore.items()
            },
        }

    diag_input = build_model_data(
        cfg,
        exp_data.full_window,
        phase="analysis",
    )

    diags = _compute_diags(
        model,
        model_input=diag_input,
        zs=sol.ys,
    )

    return {
        f"diagnostics_trained/{k}": np.asarray(v)
        for k, v in diags.items()
    }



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
