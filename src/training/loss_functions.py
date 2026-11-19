"""
Build loss functions for neural differential equation experiments

Responsibilities:
- Define loss functions that call the model
"""

from __future__ import annotations
from typing import Optional, Any
from collections.abc import Callable
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
from jax.scipy.stats import nbinom, norm
import equinox as eqx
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


def _point_prediction(model: Any,
                      model_input: SeriesData,
                      args: Optional[Any] = None,
                      ) -> Array:
    """
    Model prediction for the point metrics (mse, mae, rmse, ...).
    Noise maps (NegBinNoise, LogNormalNoise, HeteroscedasticNoise, ...) return
    (mean, noise parameter); the point metrics score the mean only, so they work on
    any model, e.g. an mse warm-up stage before a likelihood stage.

    Returns:
        preds - predicted mean, one value per time point

    Args:
        model:       model to evaluate.
        model_input: SeriesData window passed to the model.
        args:        optional extra arguments passed through to the model.
    """
    preds = model(model_input=model_input, args=args)
    if isinstance(preds, tuple):
        preds = preds[0]
    return preds


def mse_loss(model: Any,
            model_input : SeriesData,
            args: Optional[Any] = None,
            ) -> Float[Array,""]:
    """
    Mean Squared Error
    """
    obs = model_input.y
    preds = _point_prediction(model, model_input, args)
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
    preds = _point_prediction(model, model_input, args)
    _check_shapes(preds, obs)
    mae = jnp.mean(jnp.abs(preds - obs))
    return mae



def rmse_loss(model: Any,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> Float[Array,""]:
    """
    Root Mean Squared Error
    For maps that return (mean, noise) only the mean is used.
    """
    obs = model_input.y
    preds = _point_prediction(model, model_input, args)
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
    preds = _point_prediction(model, model_input, args)
    _check_shapes(preds, obs)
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
    preds = _point_prediction(model, model_input, args)
    _check_shapes(preds, obs)
    mape =jnp.mean(jnp.abs((obs - preds) / (jnp.abs(obs) + eps))) * 100
    return mape


def _to_data_units(model: Any, values: Array) -> Array:
    """
    Undo the target scaling: back to the units of the data (cases, gc/L, ...).
    Used by the count likelihoods (Poisson / negative binomial), which tie the noise to
    the size of the value and so are only meaningful in event units. Uses the model's
    target_scaler.inverse_transform, which works for every scaler (identity, max, minmax,
    standard, log_std) and inside jit.

    Returns:
        values_data - values in data units; unchanged if the model has no target_scaler

    Args:
        model:  model with a target_scaler field (BaseODE); test doubles may lack it
        values: observations or predictions in scaled model units
    """
    scaler = getattr(model, "target_scaler", None)
    if scaler is None:
        return values
    return scaler.inverse_transform(values)


def poisson_nll_loss(model: Any,
                     model_input: SeriesData,
                     args: Optional[Any] = None,
                     ) -> Float[Array, ""]:
    """
    Poisson negative log-likelihood
    pred is clipped to avoid log(0).
    Computed on event counts: obs and preds are de-scaled first (_to_data_units).
    """
    eps = 1e-10
    obs   = _to_data_units(model, model_input.y)
    preds = _to_data_units(model, _point_prediction(model, model_input, args))
    pred_safe   = jnp.maximum(preds, eps)
    nll         = jnp.mean(pred_safe - obs * jnp.log(pred_safe))
    return nll


def negative_binomial_loss(model: Any,
                     model_input: SeriesData,
                     args: Any | None = None,
                     ) -> Float[Array, ""]:
    """
    Variance  = preds + preds**2/r
    log_r comes from prediction map, trainable, log_scale

    Args:
        model: model whose prediction map returns (preds, log_r), i.e. NegBinNoise.
            preds must be > 0; any y_scaler works (de-scaled to counts here).
        model_input: SeriesData; model_input.y holds the observed counts.
        args: optional extra arguments passed through to the model.

    Returns:
        neg_binom_likeli: negative log-likelihood of the observed counts under
            a negative binomial with mean preds and dispersion r = exp(log_r).
    """
    eps = 1e-10
    preds,log_r = model(model_input=model_input, args=args)
    # on event counts, whatever the y_scaler (see _to_data_units)
    obs   = _to_data_units(model, model_input.y)
    pred_safe   = jnp.maximum(_to_data_units(model, preds), eps)
    disp_para = jnp.exp(log_r)
    # jax's nbinom uses (n, p); mean mu and dispersion r give n = r, p = r / (r + mu)
    neg_binom_likeli = -nbinom.logpmf(obs, disp_para, disp_para / (disp_para + pred_safe))
    return jnp.mean(neg_binom_likeli)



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
    preds = _point_prediction(model, model_input, args)
    _check_shapes(preds, obs)
    log_mse =jnp.mean((jnp.log(preds + eps) - jnp.log(obs + eps)) ** 2.0)
    return log_mse


def lognormal_nll_loss(model: Any,
                       model_input: SeriesData,
                       args: Optional[Any] = None,
                       ) -> Float[Array, ""]:
    """
    Log-normal negative log-likelihood with one learned noise scale:
    log(obs) ~ Normal(log(preds), sigma**2), sigma = exp(log_sigma).
    preds is the median of obs (not the mean).
    Same as log_mse plus a learned sigma; used for wastewater concentration
    in Schmid et al. 2026.

    Args:
        model: model whose prediction map returns (preds, log_sigma), i.e.
            LogNormalNoise (e.g. around PredictShedding). preds must be > 0.
        model_input: SeriesData; model_input.y holds the observed values (> 0).
        args: optional extra arguments passed through to the model.

    Returns:
        lognormal_nll: mean over time points of the negative log-likelihood,
            constants included.
    """
    eps   = 1e-10
    obs   = model_input.y
    preds, log_sigma = model(model_input=model_input, args=args)
    _check_shapes(preds, obs)
    log_obs  = jnp.log(jnp.maximum(obs, eps))
    log_pred = jnp.log(jnp.maximum(preds, eps))
    # log-normal density = normal density of log(y), divided by y (hence - log_obs)
    lognormal_nll = -(norm.logpdf(log_obs, log_pred, jnp.exp(log_sigma)) - log_obs)
    return jnp.mean(lognormal_nll)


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
    sol = model.solve(model_input=model_input, args=args)  # (T, D)
    residuals = jnp.sum(sol.ys, axis=-1) / N - 1.0     # (T,)
    return jnp.mean(residuals ** 2.0)



# --------------------------------
# Regularisers
# ---------------------------------------




def _find_linear_weights(model):
    """
    For regularisation we need to target the weights of the NN

    Args:
        model: equinox model; its predictor (prediction map) is excluded.

    Returns:
        weights: list of weight matrices of every eqx.nn.Linear layer in the
            dynamics networks (biases not included).
    """
    # only want to find NN of correction network not prediction maps e.g. readout
    dynamics = eqx.tree_at(lambda m: m.predictor, model, None)   # drop the prediction map
    is_linear = lambda x: isinstance(x, eqx.nn.Linear)
    layers = [x for x in jax.tree_util.tree_leaves(dynamics, is_leaf=is_linear)
              if is_linear(x)]
    return [layer.weight for layer in layers]

def l2_weights_reg(model: Any,
                   model_input: SeriesData,
                   args: Any | None = None, ) -> Float[Array, ""]:
    """
    L2 regularisation ; punish big weights
    Ridge

    Args:
        model: equinox model
        model_input: SeriesData
        args: optional extra arguments passed through to the model.

    Returns:
        penalty: sum of w**2 over all dynamics-network weights
            (predictor excluded).
    """
    return sum(jnp.sum(w **2) for w in _find_linear_weights(model))

def l1_weights_reg(model: Any,
                model_input: SeriesData,
                args: Any | None  = None, ) -> Float[Array, ""]:
    """
    L1 regularisation; punish number of connections
    Lasso

    Args:
        model: equinox model
        model_input: SeriesData
        args: optional extra arguments passed through to the model.

    Returns:
        penalty: sum of |w| over all dynamics-network weights
            (predictor excluded).
    """
    return sum(jnp.sum(jnp.abs(w)) for w in _find_linear_weights(model))

def deriv_nn_reg(model: Any,
                model_input: SeriesData,
                args: Any | None  = None, ) -> Float[Array, ""]:
    """
    mean of derivative of nn output
    sum used in WW
     Args:
        model: equinox model
        model_input: SeriesData
        args: optional extra arguments passed through to the model.
    Returns:
        penalty: mean over time points and corrections of the squared
            finite-difference slope of the NN output along the solved
            trajectory. UDE only (needs model.evaluate_nn_output).
    """
    if not hasattr(model, "evaluate_nn_output"):
        raise AttributeError(
            f"deriv_nn_reg needs a UDE; {type(model).__name__} has no evaluate_nn_output")
    sol = model.solve(model_input=model_input, args=args)
    out = model.evaluate_nn_output(sol.ts, sol.ys)
    # finite difference
    slope = jnp.diff(out, axis=0) / jnp.diff(sol.ts)[:,None]
    return jnp.mean(slope**2)


LOSS_REGISTRY: dict[str, LossFn] = {
    "mse":                  mse_loss,
    "mae":                  mae_loss,
    "rmse":                 rmse_loss,
    "rel_rmse":             rel_rmse_loss,
    "nll":                  nll_loss,
    "mape":                 mape_loss,
    "poisson_nll":          poisson_nll_loss,
    "log_mse":              log_mse_loss,
    "neg_binom" : negative_binomial_loss,
    "lognormal_nll":        lognormal_nll_loss,
    # regulariser
    "compartment_simplex":  compartment_simplex_reg,
    "l1_reg" : l1_weights_reg,
    "l2_reg" : l2_weights_reg,
    "deriv_nn_reg" : deriv_nn_reg,
}



def loss_factory(loss_choice: str = "mse") -> LossFn:
    """
    Returns a loss function by registry key.
    """
    key = loss_choice.lower()
    if key not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss: '{key}'. Available: {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[key]




# losses that read the observations as event counts (0, 1, 2, ...)
COUNT_LOSSES: frozenset[str] = frozenset({"neg_binom", "poisson_nll"})


def loss_names(loss_cfg: Any) -> set[str]:
    """
    Registry keys used by a loss config.

    Returns:
        names - {"mse"} for a plain loss, every term's fn for a CombinedLoss,
                empty for any other _target_

    Args:
        loss_cfg: cfg.training.loss, a string or a config with _target_ (and terms)
    """
    if isinstance(loss_cfg, str):
        return {loss_cfg.lower()}
    if hasattr(loss_cfg, "terms"):
        return {str(t["fn"]).lower() for t in loss_cfg.terms}
    return set()


def check_counts_for_count_loss(loss_cfg: Any, data_cfg: Any) -> None:
    """
    Count likelihoods (neg_binom, poisson_nll) need the observations in event units.
    Any y_scaler is fine (the losses de-scale with the model's target_scaler), but
    observation_space: fractions (cases / population) is not undone there: Poisson would
    read 0.003 as 0.003 events and neg_binom would fit r on the wrong scale, so the fit and
    the UQ bands would be meaningless. Raise at startup instead.

    Returns:
        None. Raises ValueError if a count loss is used on fractions.

    Args:
        loss_cfg: cfg.training.loss
        data_cfg: cfg.data (reads modelling_space.observation_space)
    """
    used = loss_names(loss_cfg) & COUNT_LOSSES
    if not used:
        return
    obs_space = str(getattr(data_cfg.modelling_space, "observation_space", "counts")).lower()
    if obs_space != "counts":
        raise ValueError(
            f"{sorted(used)} needs event counts: set "
            f"data.modelling_space.observation_space: counts (got {obs_space})"
        )

def _likelihood_predictors() -> dict[str, tuple]:
    """
    Which prediction maps each noise likelihood needs (it unpacks their second output).

    Returns:
        table - loss registry key -> tuple of predictor classes it works with

    Imported here, not at module level, so loss_functions does not depend on the models.
    """
    from src.models.model_utils.prediction_maps import (
        HeteroscedasticNoise, HeteroscedasticReadout, LogNormalNoise, NegBinNoise,
    )
    return {
        "neg_binom":     (NegBinNoise,),
        "lognormal_nll": (LogNormalNoise,),
        "nll":           (HeteroscedasticNoise, HeteroscedasticReadout),
    }


def check_loss_matches_predictor(loss_cfg: Any, predictor: Any) -> None:
    """
    Noise likelihoods read the predictor's noise parameter (log_r, log_sigma, log_var), so
    a wrong pairing runs silently with nonsense. Check once at startup:
      - a likelihood without its predictor            -> ValueError
      - a noise predictor without its likelihood       -> printed warning only: valid for a
        point-loss stage (e.g. an mse warm-up), but its noise parameter is not trained
    Takes a loss *config*, so a staged schedule can call it once per stage.

    Returns:
        None. Raises ValueError on a likelihood/predictor mismatch.

    Args:
        loss_cfg:  cfg.training.loss (string or CombinedLoss config)
        predictor: model.predictor
    """
    table = _likelihood_predictors()
    used = loss_names(loss_cfg)
    pred_name = type(predictor).__name__
    for name in used & set(table):
        if not isinstance(predictor, table[name]):
            needs = " or ".join(c.__name__ for c in table[name])
            raise ValueError(
                f"loss {name} needs prediction map {needs}, got {pred_name}; "
                f"choose the matching noise model, e.g. noise=... in configs/noise/"
            )
    own = [name for name, classes in table.items() if isinstance(predictor, classes)]
    if own and not used & set(own):
        print(f"Warning: prediction map {pred_name} has a noise parameter that loss "
              f"{sorted(used)} does not train (expected {own[0]}); "
              f"fine for a point-loss warm-up stage")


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
