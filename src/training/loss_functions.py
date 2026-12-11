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

def _check_shapes(preds: Array, obs: Array) -> None:
    """
    Raise if predictions and observations differ in shape.

    Without this, a (T, 1) prediction against a (T,) observation
    broadcasts to (T, T) and the loss is silently wrong.
    Under jit this runs at trace time only, so it costs nothing per step.

    Returns:
        None. Raises ValueError on mismatch.

    Args:
        preds: model output.
        obs: observed series, model_input.y.
    """
    if preds.shape != obs.shape:
        raise ValueError(
            f"shape mismatch: preds {preds.shape} vs obs {obs.shape}"
        )


def mse_loss(model: Any,
            model_input : SeriesData,
            args: Optional[Any] = None,
            ) -> Float[Array,""]:
    """
    Mean Squared Error
    """
    obs = model_input.y
    preds = model(model_input=model_input, args=args)
    _check_shapes(preds, obs)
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
    _check_shapes(preds, obs)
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
    _check_shapes(preds, obs)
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
    _check_shapes(preds, obs)
    rmse = jnp.sqrt(jnp.mean((preds - obs)**2))
    eps = 1e-10
    rel_rmse = rmse / (obs_mean + eps)
    return rel_rmse


def obs_nll_loss(model: Any,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, ""]:
    """
    Mean negative log-likelihood of the observations under the model's observation model
    (model.noise, configs/noise/): the prediction is the mean of p(y | prediction).
    Units depend on the observation model (negative binomial: counts; the others: scaled units).
    """
    noise = getattr(model, "noise", None)
    if noise is None:
        raise ValueError("loss obs_nll needs an observation model: select one from the noise "
                         "config group, e.g. noise=negative_binomial")
    obs = model_input.y
    preds = model(model_input=model_input, args=args)
    _check_shapes(preds, obs)
    return jnp.mean(noise.nll(preds, obs, model.target_scaler))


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
    _check_shapes(preds, obs)
    mape =jnp.mean(jnp.abs((obs - preds) / (jnp.abs(obs) + eps))) * 100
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
    _check_shapes(preds, obs)
    log_mse =jnp.mean((jnp.log(preds + eps) - jnp.log(obs + eps)) ** 2.0)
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

    Evaluated at the observation days only (rows obs_end of the grid solution), so
    its weight doesn't change with the number of unobserved grid days.

    Args:
        model       - compartment model with .N and .solve
        model_input - data window; obs_end picks the observation days
        args        - optional extra inputs for the vector field

    Returns:
        penalty - mean over observation days of (sum z / N - 1)^2
    """
    N = model.N
    sol = model.solve(model_input=model_input, args=args)  # (G, D) on the grid
    zs_obs = sol.ys[model_input.obs_end]                    # (T, D)
    residuals = jnp.sum(zs_obs, axis=-1) / N - 1.0          # (T,)
    return jnp.mean(residuals ** 2.0)


LOSS_REGISTRY: dict[str, LossFn] = {
    "mse":                  mse_loss,
    "mae":                  mae_loss,
    "rmse":                 rmse_loss,
    "rel_rmse":             rel_rmse_loss,
    "obs_nll":              obs_nll_loss,
    "mape":                 mape_loss,
    "poisson_nll":          poisson_nll_loss,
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

    # The jitted training step takes the loss as a static argument, so it must compare by
    # value: every run instantiates its own CombinedLoss, and with identity comparison each
    # start of a multistart would trace and compile its training again. The terms are
    # (float weight, module-level registry function), so the tuple compares by value.
    def __eq__(self, other: object) -> bool:
        return isinstance(other, CombinedLoss) and tuple(self._terms) == tuple(other._terms)

    def __hash__(self) -> int:
        return hash(tuple(self._terms))


def uses_obs_nll(loss_cfg: Any) -> bool:
    """
    Whether a training.loss config trains an observation model, i.e. contains obs_nll.

    Returns:
        uses - True if the loss is obs_nll, or a CombinedLoss with an obs_nll term

    Args:
        loss_cfg - training.loss: a registry name (str), or a CombinedLoss config block
                   with `terms`
    """
    if isinstance(loss_cfg, str):
        return loss_cfg.lower() == "obs_nll"
    return any(str(t["fn"]).lower() == "obs_nll" for t in loss_cfg.get("terms", []))
