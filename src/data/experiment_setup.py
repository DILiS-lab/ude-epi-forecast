"""
This layer takes in raw numerical data
1) scales it by config chosen functions e.g max, standard
2) constructs the train / forecast split
"""
from __future__ import annotations
import numpy as np
from omegaconf import DictConfig, OmegaConf
# local imports
from src.data.data_scalings import DataScaler, scaler_factory
import src.data.data_structures as data_st

def build_exp_data(cfg: DictConfig,
                    raw_time_series: data_st.RawTimeSeries,
                    )->data_st.ExpData:
    """
    Data scaling and train_test split
    Utilises ExpData dataclass and implements a hard data split

    Args:
        cfg             - full config (data, experiments)
        raw_time_series - RawTimeSeries from load_preprocess

    Returns:
        experiment_data - ExpData with the training, forecast and full windows, each a
                          SeriesData on the same solver grid (starts at the first
                          training observation, step data.time.grid_step, default 1)
    """
    # splitting struct on idx
    split_struct = _compute_split(cfg, raw_time_series)

    # NOTE: t_scale is anchored to the last TRAINING timestep in forecast mode only.
    # In forecast mode the model shouldn't "know" the full dataset runs to day 99
    # when training ends at day 22 — that's data leakage. Forecast timestamps will
    # then have ts_scaled > 1.0 (honest extrapolation).
    # In frac_holdout mode the full dataset is the universe, so t_scale = dataset_end
    # is fine and keeps the optimisation landscape unchanged.
    time_scaling = cfg.data.time.time_scaling
    mode = str(cfg.experiments.mode).lower()
    if mode == "forecast":
        train_end_raw = float(raw_time_series.ts_raw[split_struct.train_mask][-1])
        _, t_scale = _time_scaling(raw_time_series.ts_raw, time_scaling,
                                   train_end=train_end_raw)
    else:
        _, t_scale = _time_scaling(raw_time_series.ts_raw, time_scaling)

    # construct training window
    y_train_raw = raw_time_series.y_model[split_struct.train_mask]
    y_train_scaled, target_scaler = _apply_target_scaling(cfg.data, y_train_raw)

    # compute population in observation space
    N_model = _compute_parameter_N(cfg, target_scaler)

    # Build our two windows : train & forecast
    y_forecast = raw_time_series.y_model[split_struct.forecast_mask]
    # Use the same scaling as y_train
    y_forecast_scaled = target_scaler.transform(np.asarray(y_forecast))

    # Solver grid, shared by all three windows: starts at the first training
    # observation (where z0 sits) in steps of grid_step days.
    # ts_scaled is ts_raw / t_scale, so the windows' ts are unchanged.
    ts_raw = np.asarray(raw_time_series.ts_raw, dtype=float)
    t0_raw = float(ts_raw[split_struct.train_mask][0])
    grid_step = float(OmegaConf.select(cfg, "data.time.grid_step", default=1.0))



    train_window = data_st.make_series_data(
        ts_raw=ts_raw[split_struct.train_mask],
        y=y_train_scaled,
        t0_raw=t0_raw, grid_step=grid_step, t_scale=t_scale,
        )



    forecast_window = data_st.make_series_data(
        ts_raw=ts_raw[split_struct.forecast_mask],
        y=y_forecast_scaled,
        t0_raw=t0_raw, grid_step=grid_step, t_scale=t_scale,
        )


    full_mask = split_struct.train_mask | split_struct.forecast_mask
    y_full = raw_time_series.y_model[full_mask]
    y_full_scaled = target_scaler.transform(np.asarray(y_full))



    full_window = data_st.make_series_data(
        ts_raw=ts_raw[full_mask],
        y=y_full_scaled,
        t0_raw=t0_raw, grid_step=grid_step, t_scale=t_scale,
    )



    experiment_data = data_st.ExpData(
        training = train_window,     # class
        forecast = forecast_window,  # class
        full_window = full_window,   # class
        split_meta=split_struct,     # class
        raw=raw_time_series,         # class
        target_scaler=target_scaler, # class
        t_scale=t_scale,
        N_scaled=N_model,
    )

    return experiment_data

















def _compute_split(
        cfg: DictConfig,
        raw: data_st.RawTimeSeries,
        )->data_st.SplittingStruct:
        """
        There are two modes of splitting
        """
        mode = str(cfg.experiments.mode).lower()

        if mode == "forecast":
            # {----[*****]xxxx-----} <---- dataset
            # {} := dataset subset
            # -  := data
            # [] := training window
            # *  := training data point
            # x  := forecasting point
            #[train_start , train_end]
            # forecast_end = train_end  +horizon
            ts = np.asarray(raw.ts_raw)
            train_mask = _resolve_train_mask(cfg, ts)
            n_train = int(train_mask.sum()) # True = 1
            horizon = int(cfg.experiments.horizon)
            t_end = ts[train_mask][-1]
            # [-1] last true value in train_mask
            # in case training_window doesn't start at dataset_start
            t_forecast_end = t_end + horizon
            forecast_mask  = (ts > t_end) & (ts <= t_forecast_end)



        elif mode == "frac_holdout":
            # {=[**********/xxxx=]} <---- dataset
            # / := train frac
            # {=[ ]=} , dataset subset = training window
            # forecast = fractionally split data
            n_tot = len(raw.ts_raw)
            train_frac = float(cfg.experiments.train_fraction)
            n_train = int(max(2, train_frac * n_tot)) # guard >1
            n_train = int(min(n_train, n_tot - 1)) # guard < len(subset)

            train_mask = np.zeros(n_tot, dtype=bool)
            train_mask[:n_train] = True

            forecast_mask = np.zeros(n_tot, dtype=bool)
            forecast_mask[n_train:] = True

        else:
            raise ValueError(f"Unknown exp mode, recieved:{mode}")

        # package universal structure
        split_struct = data_st.SplittingStruct(
            n_train = n_train,
            n_forecast = int(forecast_mask.sum()),
            train_mask = train_mask,
            forecast_mask = forecast_mask,
        )
        return split_struct









def _resolve_train_mask(cfg: DictConfig,
                        ts_raw: np.ndarray,
                        )-> np.ndarray: # boolean mask
    """
    Returns a Boolean mask for the training window [train_start, train_end]
    (integer bounds on the index-based time axis).
    """
    train_start = float(cfg.experiments.train_start)
    train_end   = float(cfg.experiments.train_end)
    return (ts_raw >= train_start) & (ts_raw <= train_end)





def _compute_parameter_N(cfg: DictConfig, target_scaler)-> float:
    """
    computes ode parameter N
    """
    obs_space = str(cfg.data.modelling_space.observation_space).lower()
    # NOTE : at the moment maybe only meaningful for max scaler
    if obs_space == "fractions":
        N_model = 1.0
    elif obs_space == "counts":
        # temporary old behaviour:
        #y_scale = float(getattr(target_scaler, "max_val", 1.0))
        population = np.asarray(cfg.data.population)
        N_model = target_scaler.transform(population)
        #N_model = float(cfg.data.N) / y_scale
    else:
        raise ValueError(f"Unknown latent/model space: {obs_space}")
    return float(N_model)





def _time_scaling(ts_raw: np.ndarray,
                  time_scaling: str,
                  train_end: float | None = None,
                  )-> tuple[np.ndarray, float]:
    """
    scales the time data
    """
    # time scaling
    if time_scaling == "max":
        anchor = train_end if train_end is not None else ts_raw[-1]
        t_scale = np.maximum(anchor, 1.0)
        ts_scaled = ts_raw / t_scale

    elif time_scaling in ["none", "identity", "no"]:
        t_scale = 1.0
        return ts_raw, t_scale
    else:
        raise ValueError(f"Unknown time_scaling: {time_scaling}")

    return ts_scaled, float(t_scale)


def _apply_target_scaling(data_cfg: DictConfig,
                          y_base: np.ndarray,
                          )-> tuple[np.ndarray, DataScaler]:
    """
    Scale observations and optionally propagate population through the same scaler.
    Returns: y_scaled, target scaler class,
    """
    scaler_choice = getattr(data_cfg.modelling_space,
                            "y_scaler", "identity")

    if scaler_choice is None:
        raise TypeError(
            "data.modelling_space.y_scaler must be a string, " \
            "see registry in src.data.data_scalings"
        )

    scaler_cls = scaler_factory(scaler_choice)
    target_scaler = scaler_cls.fit(y_base)
    y_scaled = target_scaler.transform(y_base)

    return np.asarray(y_scaled), target_scaler
