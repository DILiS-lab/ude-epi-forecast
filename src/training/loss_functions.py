"""
Build loss functions for neural differential equation experiments

Responsibilities:
- Define loss functions that call the model
"""

from __future__ import annotations
from typing import Optional, Any
from collections.abc import Callable
import jax.numpy as jnp
from jaxtyping import Float, Array
#local
from src.data.data_structures import SeriesData

LossFn = Callable[
    [Any, SeriesData, Optional[Any]],Float[Array, ""],
    ]

def mse_loss(model: Any,
            model_input : SeriesData,
            args: Optional[Any] = None,
            ) -> Float[Array,""]:
    """
    Mean Squared Error
    """
    obs = model_input.y
    preds = model(model_input=model_input, args=args)
    mse = jnp.mean((preds - obs)**2)
    return mse


def mae_loss(model: Any,
             model_input: SeriesData,
             args: Optional[Any] = None,
             ) -> Float[Array, ""]:
    """
    Mean Absolute Error
    """
    obs = model_input.y
    preds = model(model_input=model_input,args=args)
    mae = jnp.mean(jnp.abs(preds - obs))
    return mae



def rmse_loss(model: Any,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> Float[Array,""]:
    """
    Root Mean Squared Error
    """
    obs = model_input.y
    preds = model(model_input=model_input,args=args)
    rmse = jnp.sqrt(jnp.mean((preds - obs)**2))
    return rmse

def rel_rmse_loss(model: Any,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> Float[Array,""]:
    """
    Relative root mean squared error
    """
    obs = model_input.y
    obs_mean = jnp.mean(obs)
    preds = model(model_input=model_input,args=args)
    rmse = jnp.sqrt(jnp.mean((preds - obs)**2))
    eps = 1e-10
    rel_rmse = rmse / (obs_mean + eps)
    return rel_rmse


def nll_loss(model: Any,
             model_input: SeriesData,
             args: Optional[Any] = None,
             ) -> Float[Array, ""]:
    """
    Gaussian negative log-likelihood for models that output (mean, log_var).
    """
    obs = model_input.y
    mean, log_var = model(model_input=model_input, args=args)
    nll = 0.5 * jnp.mean(log_var + (obs - mean) ** 2 * jnp.exp(-log_var))
    return nll


def mape_loss(model: Any,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> Float[Array, ""]:
    """
    Mean Absolute Percentage Error.
    Returns a value in [0, 100] where 100 = 100% error.
    """
    eps = 1e-10
    obs = model_input.y
    preds = model(model_input=model_input, args=args)
    mape = jnp.mean(jnp.abs((obs - preds) / (jnp.abs(obs) + eps))) * 100
    return mape


def poisson_nll_loss(model: Any,
                     model_input: SeriesData,
                     args: Optional[Any] = None,
                     ) -> Float[Array, ""]:
    """
    Poisson negative log-likelihood
    pred is clipped to avoid log(0).
    """
    eps = 1e-8
    obs   = model_input.y
    preds = model(model_input=model_input, args=args)
    pred_safe   = jnp.maximum(preds, eps)
    nll         = jnp.mean(pred_safe - obs * jnp.log(pred_safe))
    return nll


def huber_loss(model: Any,
               model_input: SeriesData,
               args: Optional[Any] = None,
               ) -> Float[Array, ""]:
    """
    Huber loss: quadratic for |r| <= delta, linear beyond.
    https://en.wikipedia.org/wiki/Huber_loss
    More robust to outliers than MSE
    """
    delta = 1.0
    obs   = model_input.y
    preds = model(model_input=model_input, args=args)
    residuals = preds - obs
    abs_res   = jnp.abs(residuals)
    quadratic = 0.5 * residuals ** 2.0
    linear = delta * (abs_res - 0.5 * delta)
    huber  = jnp.where(abs_res <= delta, quadratic, linear)
    loss = jnp.mean(huber)
    return loss


def log_mse_loss(model: Any,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, ""]:
    """
    MSE in log-space: mean((log(pred+eps) - log(obs+eps))^2).
    Good for time series that span orders of magnitude (e.g. epidemic I compartment).
    """
    eps   = 1e-8
    obs   = model_input.y
    preds = model(model_input=model_input, args=args)
    log_mse = jnp.mean((jnp.log(preds + eps) - jnp.log(obs + eps)) ** 2.0)
    return log_mse


def compartment_simplex_reg(
    model: Any,
    model_input: SeriesData,
    args: Optional[Any] = None,
) -> Float[Array, ""]:
    """
    Punish deviation from the population simplex: (sum z[i]) = N,
    Intended for SIR / SEIR models that don't hard-enforce mass conservation
    (e.g.NN corrections to the derivs
    """
    N = model.N
    sol = model.solve(model_input=model_input, args=args)                            # (T, D)
    residuals = jnp.sum(sol.ys, axis=-1) / N - 1.0     # (T,)
    return jnp.mean(residuals ** 2.0)


LOSS_REGISTRY: dict[str, LossFn] = {
    "mse":                  mse_loss,
    "mae":                  mae_loss,
    "rmse":                 rmse_loss,
    "rel_rmse":             rel_rmse_loss,
    "nll":                  nll_loss,
    "mape":                 mape_loss,
    "poisson_nll":          poisson_nll_loss,
    "huber":                huber_loss,
    "log_mse":              log_mse_loss,
    "compartment_simplex":  compartment_simplex_reg,
}



def loss_factory(loss_choice: str = "mse") -> LossFn:
    """
    Returns a loss function by registry key.
    """
    key = loss_choice.lower()
    if key not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss: '{key}'. Available: {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[key]




class CombinedLoss:
    """
    Weighted sum of loss functions / regularisers.

    Each term is a dict with keys:
        fn     : str  — registry key (e.g. "mse", "compartment_simplex")
        weight : float

    Config example:
        loss:
          _target_: src.training.loss_functions.CombinedLoss
          terms:
            - {fn: mse,                 weight: 1.0}
            - {fn: compartment_simplex, weight: 0.01}
    """

    def __init__(self, terms: list[dict]):
        self._terms: list[tuple[float, LossFn]] = [
            (float(t["weight"]), loss_factory(t["fn"])) for t in terms
        ]

    def __call__(
        self,
        model: Any,
        model_input: SeriesData,
        args: Optional[Any] = None,
    ) -> Float[Array, ""]:
        total = sum(  # type: ignore[return-value]
            w * fn(model, model_input, args) for w, fn in self._terms
        )
        return total

    def __repr__(self) -> str:
        parts = [f"{w}×{fn.__name__}" for w, fn in self._terms]
        return f"CombinedLoss({' + '.join(parts)})"
