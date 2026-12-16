"""
Persistence baseline: tomorrow is today. The forecast is the last training observation, flat.

In sample (the training window), each day is predicted by the day before (lag 1); the first day
has no day before and is predicted by itself (zero residual). The same convention as the LSTM.

Nothing is fitted by gradient descent: train() reads the last training value off the data and
records the in-sample loss (cfg.training.loss on the lag-1 predictions) as a one-entry history.

Pipeline interface: src/models/abstract_model.py.
"""
# pylint: disable=trailing-whitespace
from __future__ import annotations
from typing import Any, Callable, Optional
from omegaconf import DictConfig
import hydra
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.data.data_structures import ExpData, SeriesData
from src.data.data_scalings import DataScaler
from src.models.abstract_model import AbstractModel, Forecast
from src.models.model_utils.observation_models import ObservationModel


def lag_one(y: Float[Array, "T"]) -> Float[Array, "T"]:
    """
    Returns:
        preds - y shifted by one observation: preds[0] = y[0], preds[t] = y[t-1]

    Args:
        y - observations, scaled
    """
    return jnp.concatenate([y[:1], y[:-1]])


class Persistence(AbstractModel):
    """
    Last-value persistence. last_value is an array leaf (the last training observation, scaled),
    so model.eqx save / load works like for every other model.
    """
    last_value: Float[Array, ""]
    target_scaler: DataScaler = eqx.field(static=True)
    # no observation model: point forecasts only (kept as a field so getattr(model, "noise")
    # reads None, as for a BaseODE trained without one)
    noise: Optional[ObservationModel] = None

    def __init__(self,
                 *,
                 model_input: SeriesData,
                 target_scaler: DataScaler,
                 noise: Optional[ObservationModel] = None,
                 **kwargs: Any,
                 ) -> None:
        """
        Args:
            model_input   - training window (scaled); its last observation is the start value
            target_scaler - the data's scaler (scaled <-> observation units)
            noise         - must be None: persistence has no observation model
            kwargs        - the rest of build_model's arguments (key, t_scale, N_model,
                            kinetic_start, z0_start), unused
        """
        del kwargs
        if noise is not None:
            raise ValueError("Persistence has no observation model: use noise=null")
        self.last_value = jnp.asarray(model_input.y[-1])
        self.target_scaler = target_scaler
        self.noise = None

    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        """
        In-sample prediction: lag 1 on the window's own observations.

        Args:
            model_input - data window (scaled)
            args        - unused

        Returns:
            preds - (T,), preds[0] = y[0], preds[t] = y[t-1]
        """
        return lag_one(model_input.y)

    def train(self,
              cfg: DictConfig,
              exp_data: ExpData,
              *,
              log_callback: Optional[Callable] = None,
              ) -> tuple[Persistence, dict[str, Any]]:
        """
        Takes the last training observation; nothing else to fit.

        Returns:
            model   - with last_value = the last training observation
            history - one entry: train/loss (cfg.training.loss on the lag-1 predictions),
                      train/rmse, train/epoch = [0], train/final_epoch = 0
        """
        # imported here: src.training imports src.utils, which imports src.models
        from src.training.loss_functions import loss_factory  # pylint: disable=import-outside-toplevel
        from src.utils import run_logging  # pylint: disable=import-outside-toplevel

        training = exp_data.training
        model = eqx.tree_at(lambda m: m.last_value, self, jnp.asarray(training.y[-1]))

        loss_cfg = cfg.training.loss
        loss_fn = loss_factory(loss_cfg) if isinstance(loss_cfg, str) else hydra.utils.instantiate(loss_cfg)
        loss = loss_fn(model, training)

        history: dict[str, Any] = run_logging.metric_columns(
            run_logging.metric_arrays(model, loss), first_epoch=0)
        if log_callback is not None:
            log_callback({k: v[0] for k, v in history.items()}, 0)
        history["train/final_epoch"] = 0
        print(f"Persistence: last training value {float(model.last_value):.5g} (scaled), "
              f"in-sample loss {float(loss):.5f}")
        return model, history

    def forecast(self, exp_data: ExpData) -> Forecast:
        """
        Lag 1 on the training days, then last_value on every forecast day. The grid is the
        observation days (no solver grid).

        Returns:
            forecast - Forecast(obs, grid_ts = full_window.ts, grid = obs)
        """
        n_train = exp_data.training.y.shape[0]
        full = exp_data.full_window
        n_forecast = full.y.shape[0] - n_train
        preds = jnp.concatenate([lag_one(exp_data.training.y),
                                 jnp.full((n_forecast,), self.last_value)])
        return Forecast(obs=preds, grid_ts=full.ts, grid=preds)
