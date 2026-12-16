"""
LSTM baseline: a recurrent network that predicts the next day from the day before.

Step t sees (y_{t-1}, t): the previous observation (scaled) and the model time of the day being
predicted (days / t_scale, like the MlpNode's non-autonomous input). The stacked LSTM cells
feed a linear readout through softplus, so the prediction is always positive (the negative
binomial and log-normal observation models need a positive mean).

Training (teacher forcing): over the training window every step gets the observed y_{t-1};
__call__ returns the one-step-ahead predictions. Day 0 has no day before: its prediction is
y_0 itself (zero residual, no gradient for the network), so the shape stays (T,) and every
existing loss works unchanged.

Forecast: the teacher-forced pass over the training window, then an autoregressive rollout
over the forecast days: the first forecast day sees the last training observation, every later
day the model's own previous prediction (the mean; the observation model adds the spread).
One step per observation day.

Optional observation model (noise field, configs/noise/): trained with obs_nll like a BaseODE.

Pipeline interface: src/models/abstract_model.py.
"""
# pylint: disable=trailing-whitespace
from __future__ import annotations
from typing import Any, Callable, Optional
from omegaconf import DictConfig
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PRNGKeyArray
import equinox as eqx
# local imports
from src.data.data_structures import ExpData, SeriesData
from src.data.data_scalings import DataScaler
from src.models.abstract_model import AbstractModel, Forecast
from src.models.model_utils.observation_models import ObservationModel

# per layer: (hidden h, cell c), each (hidden_size,)
State = tuple[tuple[Float[Array, "H"], Float[Array, "H"]], ...]


class LSTM(AbstractModel):
    """
    Stacked LSTM cells (input (y_{t-1}, t)), a linear readout and softplus.
    """
    cells: tuple[eqx.nn.LSTMCell, ...]
    readout: eqx.nn.Linear
    # optional observation model p(y | prediction), trained with obs_nll; None for point
    # prediction (mse, ...). Its own optimizer group "noise" (src/training/optimizers.py)
    noise: Optional[ObservationModel]
    target_scaler: DataScaler = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)

    def __init__(self,
                 *,
                 key: PRNGKeyArray,
                 hidden_size: int,
                 num_layers: int,
                 target_scaler: DataScaler,
                 noise: Optional[ObservationModel] = None,
                 **kwargs: Any,
                 ) -> None:
        """
        Args:
            key           - the run's key (initial weights; differs per multistart row)
            hidden_size   - units per LSTM layer (configs/architecture/lstm.yaml)
            num_layers    - stacked LSTM cells
            target_scaler - the data's scaler (obs_nll and the predictive std need it)
            noise         - observation model from build_model, or None
            kwargs        - the rest of build_model's arguments (model_input, t_scale, N_model,
                            kinetic_start, z0_start), unused
        """
        del kwargs
        keys = jax.random.split(key, int(num_layers) + 1)
        hidden_size = int(hidden_size)
        self.cells = tuple(
            eqx.nn.LSTMCell(2 if i == 0 else hidden_size, hidden_size, key=keys[i])
            for i in range(int(num_layers))
        )
        self.readout = eqx.nn.Linear(hidden_size, 1, key=keys[-1])
        self.noise = noise
        self.target_scaler = target_scaler
        self.hidden_size = hidden_size

    #------------------------------------------------------#
    # one step, and the two ways of running it
    #------------------------------------------------------#

    def _zero_state(self) -> State:
        zeros = jnp.zeros((self.hidden_size,))
        return tuple((zeros, zeros) for _ in self.cells)

    def _step(self,
              state: State,
              y_prev: Float[Array, ""],
              t: Float[Array, ""],
              ) -> tuple[State, Float[Array, ""]]:
        """
        One day: input (y_prev, t) through the stacked cells, softplus(readout).

        Returns:
            state - the cells' new (h, c)
            pred  - prediction for day t (scaled, > 0)
        """
        inp = jnp.stack([y_prev, t])
        new_state = []
        for cell, hc in zip(self.cells, state):
            h, c = cell(inp, hc)
            new_state.append((h, c))
            inp = h
        pred = jax.nn.softplus(self.readout(inp)[0])
        return tuple(new_state), pred

    def _teacher_forced(self,
                        y: Float[Array, "T"],
                        ts: Float[Array, "T"],
                        ) -> tuple[State, Float[Array, "T"]]:
        """
        Steps 1..T-1 on the observed y_{t-1}; day 0 is y_0.

        Returns:
            state - the cells' state after the last day
            preds - (T,), preds[0] = y[0]
        """
        def body(state, x):
            return self._step(state, x[0], x[1])
        xs = jnp.stack([y[:-1], ts[1:]], axis=1)
        state, preds = jax.lax.scan(body, self._zero_state(), xs)
        return state, jnp.concatenate([y[:1], preds])

    #------------------------------------------------------#
    # AbstractModel
    #------------------------------------------------------#

    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        """
        One-step-ahead predictions on the window's observations (teacher forcing).

        Args:
            model_input - data window (scaled)
            args        - unused

        Returns:
            preds - (T,), preds[0] = y[0]
        """
        _, preds = self._teacher_forced(model_input.y, model_input.ts)
        return preds

    def train(self,
              cfg: DictConfig,
              exp_data: ExpData,
              *,
              log_callback: Optional[Callable] = None,
              ) -> tuple[LSTM, dict[str, Any]]:
        """
        Trains on the training window with train_orchestrator (gradient descent, cfg.training),
        like a BaseODE.
        """
        # imported here: src.training imports src.utils, which imports src.models
        from src.training.train_orchestrator import train_orchestrator  # pylint: disable=import-outside-toplevel
        return train_orchestrator(cfg=cfg,
                                  model_input=exp_data.training,
                                  model=self,
                                  log_callback=log_callback)

    def forecast(self, exp_data: ExpData) -> Forecast:
        """
        Teacher-forced over the training days, then the autoregressive rollout over the forecast
        days (each day's input is the previous day's prediction; the first forecast day's is
        the last training observation). The grid is the observation days.

        Returns:
            forecast - Forecast(obs, grid_ts = full_window.ts, grid = obs)
        """
        training = exp_data.training
        full = exp_data.full_window
        n_train = training.y.shape[0]
        ts_forecast = full.ts[n_train:]

        state, preds_train = self._teacher_forced(training.y, training.ts)

        def body(carry, t):
            state, y_prev = carry
            state, pred = self._step(state, y_prev, t)
            return (state, pred), pred
        _, preds_forecast = jax.lax.scan(body, (state, training.y[-1]), ts_forecast)

        preds = jnp.concatenate([preds_train, preds_forecast])
        return Forecast(obs=preds, grid_ts=full.ts, grid=preds)
