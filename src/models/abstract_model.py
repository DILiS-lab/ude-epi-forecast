"""
Base class for every model the pipeline trains and evaluates: UDEs, NODEs (BaseODE) and baselines.

main.py only uses this interface:

train       fit the model on the training window           model, history = model.train(cfg, exp_data)
forecast    predict the whole train + forecast window      fc = model.forecast(exp_data)
__call__    training-time prediction, called by the loss   preds = model(model_input=..., args=...)

Shared metrics, saving and plots are built from forecast() (src/utils/post_run_analysis.py).
The ODE-only analysis (compartments, corrections) runs for BaseODE models only.

Every model is an equinox Module, so the jitted training loop, model.eqx save/load and compile
reuse work for all of them. The same rules as for BaseODE apply:
- non-trainable config is eqx.field(static=True), and static fields compare by value
  (no closures, lambdas or per-run objects)
- anything that differs between runs (initial weights, start values) lives in array leaves;
  every float array leaf is trained
"""
# pylint: disable=trailing-whitespace
from __future__ import annotations
from abc import abstractmethod
from typing import Any, Callable, NamedTuple, Optional
from omegaconf import DictConfig
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.data.data_structures import ExpData, SeriesData


class Forecast(NamedTuple):
    """
    A model's prediction over the full window (exp_data.full_window: train + forecast),
    in scaled model space; post_run_analysis turns it into observation units.

    obs     - predicted mean at every observation day of the full window, shape (T,);
              the spread comes from model.noise
    grid_ts - the prediction grid in model time, shape (G,); the solver grid for an ODE,
              the observation days for a model without one
    grid    - prediction at every grid point, shape (G,)
    """
    obs: Any
    grid_ts: Float[Array, "G"]
    grid: Any


class AbstractModel(eqx.Module):
    """
    Interface shared by all models: train, forecast and the training-time prediction __call__.

    The training code also reads two attributes from the model:
    noise         - observation model (configs/noise/): the spread around the prediction,
                    None = no spread (trained with mse, ...)
    target_scaler - scaler of the observations; obs_nll uses it to turn scaled predictions
                    back into case counts
    """

    @abstractmethod
    def train(self,
              cfg: DictConfig,
              exp_data: ExpData,
              *,
              log_callback: Optional[Callable] = None,
              ) -> tuple[AbstractModel, dict[str, Any]]:
        """
        Fits the model on the training window, exp_data.training.

        Args:
            cfg          - full config (training block, loss, ...)
            exp_data     - ExpData from build_exp_data
            log_callback - optional per-epoch logger (W&B / MLflow), called as (row, step)

        Returns:
            model   - the trained model (equinox modules are immutable: a new one)
            history - per-epoch columns, at least "train/loss" and "train/epoch"
                      (saved in the results npz)
        """

    @abstractmethod
    def forecast(self, exp_data: ExpData) -> Forecast:
        """
        Predicts every observation day of exp_data.full_window (train + forecast), scaled.

        Args:
            exp_data - ExpData from build_exp_data

        Returns:
            forecast - Forecast(obs, grid_ts, grid)
        """

    @abstractmethod
    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        """
        Training-time prediction: what every loss compares with model_input.y.

        Args:
            model_input - data window (scaled)
            args        - optional extra inputs

        Returns:
            preds - prediction at the observation days of model_input, shape (T,)
        """
