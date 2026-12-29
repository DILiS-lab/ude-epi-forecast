"""
Linear baseline: the next observation is a learned linear function of the last n_lags ones.
Linear = persistence + a learned correction, with L2 (ridge) keeping the correction small

It predicts the change from the most recent value, from how far the older values are from it:

    y[t] = y[t-1] + sum_j w_j * (y[t-j] - y[t-1]),    j = 2 .. n_lags

This is a linear autoregressive model whose weights on the past sum to 1, without a constant.
With w = 0 it is persistence, so the ridge penalty pulls it towards persistence.

Fitting: ridge regression on the training window, solved directly (no gradient descent). The
values are divided by the training range first, so `ridge` means the same on every dataset.

Forecast: rolls out from the last training days on its own predictions, never below 0.
Lags count observations, not days, the same convention as Persistence.

Pipeline interface: src/models/abstract_model.py.
"""
# pylint: disable=trailing-whitespace
from __future__ import annotations
from typing import Any, Callable, Optional
from omegaconf import DictConfig
import hydra
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.data.data_structures import ExpData, SeriesData
from src.data.data_scalings import DataScaler
from src.models.abstract_model import AbstractModel, Forecast
from src.models.model_utils.observation_models import ObservationModel


def lag_matrix(y: Float[Array, "T"], n_lags: int) -> Float[Array, "T n_lags"]:
    """
    The n_lags observations before each day, oldest first. Days before the first observation
    are filled with y[0].

    Returns:
        lags - lags[t] = (y[t-n_lags], ..., y[t-1])

    Args:
        y      - observations, scaled
        n_lags - number of past observations

    Example:
        lag_matrix([1, 2, 5], 2) = [[1, 1], [1, 1], [1, 2]]
    """
    padded = jnp.concatenate([jnp.full((n_lags,), y[0]), y])
    idx = jnp.arange(y.shape[0])[:, None] + jnp.arange(n_lags)[None, :]
    return padded[idx]


def fit_ridge(y: np.ndarray, n_lags: int, ridge: float) -> np.ndarray:
    """
    Fits the weights on days 1 .. T-1 of the training window.

    Returns:
        weights - (n_lags - 1,), oldest lag first; minimises
                  sum_t (change[t] - weights @ diffs[t])^2 + ridge * |weights|^2
                  on values divided by the training range

    Args:
        y      - training observations, scaled
        n_lags - number of past observations, >= 2
        ridge  - penalty strength, >= 0
    """
    y = np.asarray(y, dtype=np.float64)
    y_range = np.ptp(y)
    if y_range > 0:
        y = y / y_range
    padded = np.concatenate([np.full(n_lags, y[0]), y])
    lags = np.stack([padded[t:t + n_lags] for t in range(1, len(y))])
    diffs = lags[:, :-1] - lags[:, -1:]
    change = y[1:] - lags[:, -1]
    # ridge as extra rows sqrt(ridge) * weights = 0; lstsq also handles ridge = 0 with few days
    design = np.concatenate([diffs, np.sqrt(ridge) * np.eye(n_lags - 1)])
    target = np.concatenate([change, np.zeros(n_lags - 1)])
    return np.linalg.lstsq(design, target, rcond=None)[0]


class Linear(AbstractModel):
    """
    Linear autoregressive model on the last n_lags observations. weights and history are array
    leaves, so model.eqx save / load works like for every other model.
    """
    weights: Float[Array, "n_lags-1"]
    history: Float[Array, "n_lags"]          # the last n_lags training observations, scaled
    target_scaler: DataScaler = eqx.field(static=True)
    n_lags: int = eqx.field(static=True)
    ridge: float = eqx.field(static=True)
    # no observation model: point forecasts only (see Persistence)
    noise: Optional[ObservationModel] = None

    def __init__(self,
                 *,
                 model_input: SeriesData,
                 target_scaler: DataScaler,
                 n_lags: int,
                 ridge: float,
                 noise: Optional[ObservationModel] = None,
                 **kwargs: Any,
                 ) -> None:
        """
        Args:
            model_input   - training window (scaled); its last n_lags observations start the forecast
            target_scaler - the data's scaler (scaled <-> observation units)
            n_lags        - past observations used, >= 2 (configs/architecture/linear.yaml)
            ridge         - penalty on the weights, >= 0
            noise         - must be None: no observation model
            kwargs        - the rest of build_model's arguments (key, t_scale, N_model,
                            kinetic_start, z0_start), unused
        """
        del kwargs
        if noise is not None:
            raise ValueError("Linear has no observation model: use noise=null")
        if n_lags < 2:
            raise ValueError(f"n_lags must be at least 2, got {n_lags} (1 is persistence)")
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        self.n_lags = int(n_lags)
        self.ridge = float(ridge)
        self.weights = jnp.zeros((self.n_lags - 1,), dtype=model_input.y.dtype)
        self.history = self._last_lags(model_input.y)
        self.target_scaler = target_scaler
        self.noise = None

    def _last_lags(self, y: Float[Array, "T"]) -> Float[Array, "n_lags"]:
        """
        Returns:
            history - the last n_lags observations of y, filled with y[0] if y is shorter
        """
        return jnp.concatenate([jnp.full((self.n_lags,), y[0]), y])[-self.n_lags:]

    def _step(self, lags: Float[Array, "... n_lags"]) -> Float[Array, "..."]:
        """
        Returns:
            pred - the next value, scaled, at least 0 counts

        Args:
            lags - the n_lags values before it, oldest first
        """
        last = lags[..., -1]
        pred = last + (lags[..., :-1] - last[..., None]) @ self.weights
        return jnp.maximum(pred, self.target_scaler.transform(jnp.zeros(())))

    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        """
        One-step-ahead predictions on the window's own observations.

        Args:
            model_input - data window (scaled)
            args        - unused

        Returns:
            preds - (T,), preds[0] = y[0], preds[t] from the observations before day t
        """
        return self._step(lag_matrix(model_input.y, self.n_lags))

    def train(self,
              cfg: DictConfig,
              exp_data: ExpData,
              *,
              log_callback: Optional[Callable] = None,
              ) -> tuple[Linear, dict[str, Any]]:
        """
        Fits the weights by ridge regression on the training window (fit_ridge).

        Returns:
            model   - with the fitted weights and the last n_lags training observations
            history - one entry: train/loss (cfg.training.loss on the one-step-ahead
                      predictions), train/epoch = [0], train/final_epoch = 0
        """
        # imported here: src.training imports src.utils, which imports src.models
        from src.training.loss_functions import loss_factory  # pylint: disable=import-outside-toplevel
        from src.utils import run_logging  # pylint: disable=import-outside-toplevel

        training = exp_data.training
        weights = jnp.asarray(fit_ridge(np.asarray(training.y), self.n_lags, self.ridge),
                              dtype=training.y.dtype)
        model = eqx.tree_at(lambda m: (m.weights, m.history), self,
                            (weights, self._last_lags(training.y)))

        loss_cfg = cfg.training.loss
        loss_fn = loss_factory(loss_cfg) if isinstance(loss_cfg, str) else hydra.utils.instantiate(loss_cfg)
        loss = loss_fn(model, training)

        history: dict[str, Any] = run_logging.metric_columns(
            run_logging.metric_arrays(model, loss), first_epoch=0)
        if log_callback is not None:
            log_callback({k: v[0] for k, v in history.items()}, 0)
        history["train/final_epoch"] = 0
        print(f"Linear: weights {np.round(np.asarray(weights), 3)} (oldest lag first), "
              f"in-sample loss {float(loss):.5f}")
        return model, history

    def forecast(self, exp_data: ExpData) -> Forecast:
        """
        One-step-ahead on the training days, then a rollout on its own predictions over the
        forecast days. The grid is the observation days (no solver grid).

        Returns:
            forecast - Forecast(obs, grid_ts = full_window.ts, grid = obs)
        """
        training = exp_data.training
        # full_window: only its length and dates are used, never the forecast days' y
        full = exp_data.full_window
        n_forecast = full.ts.shape[0] - training.ts.shape[0]

        def body(lags, _):
            pred = self._step(lags)
            return jnp.append(lags[1:], pred), pred
        _, preds_forecast = jax.lax.scan(body, self.history, length=n_forecast)

        preds = jnp.concatenate([self(model_input=training), preds_forecast])
        return Forecast(obs=preds, grid_ts=full.ts, grid=preds)
