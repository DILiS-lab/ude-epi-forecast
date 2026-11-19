"""
pytests for loss functions

1. 0 in 0 out
2. finiteness for non-zero
3. shape testing
"""
import pytest
from typing import Any
import jax
import jax.numpy as jnp
import equinox as eqx
# local
from src.training.loss_functions import *



class BlankInput(eqx.Module):
    y: jnp.ndarray

class BlankModel(eqx.Module):
    def __call__(self, model_input, args = None):
        return model_input.y

class FixedModel(eqx.Module):
    preds: jnp.ndarray
    def __call__(self, model_input, args=None):
        return self.preds


POINT_METRICS = [
mse_loss,
mae_loss,
rmse_loss,
rel_rmse_loss,
mape_loss,
log_mse_loss,
]

SYMMETRIC_METRICS = [mse_loss, mae_loss, rmse_loss, log_mse_loss]


def test_loss_factory_rejects_unknown_key():
    """
    a key not in LOSS_REGISTRY raises, and the message names the bad key
    """
    with pytest.raises(ValueError, match="Unknown loss: 'not_a_loss'"):
        loss_factory("not_a_loss")



@pytest.mark.parametrize("loss_fn",POINT_METRICS )
def test_point_metric_loss_zero(loss_fn):
    """
    zero in zero out
    """
    model = BlankModel()

    model_input = BlankInput(
        y = jnp.asarray([1.0, 2.0, 3.0])
    )
    loss = loss_fn(model=model, model_input=model_input)
    assert float(loss) == 0.0



@pytest.mark.parametrize("loss_fn",POINT_METRICS )
def test_point_metric_rejects_shape_mismatch(loss_fn):
    """
    check shape mismatch
    """
    model = FixedModel(preds=jnp.zeros((3, 1)))
    model_input = BlankInput(
            y = jnp.asarray([1.0, 2.0, 3.0])
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        loss = loss_fn(model=model, model_input=model_input)






@pytest.mark.parametrize("loss_fn",POINT_METRICS )
def test_point_metric_loss_nonzero(loss_fn):
    """
    non-zero in, non-zero out: a wrong prediction gives a finite, positive loss.
    preds and y are kept positive (log_mse takes a log, rel_rmse divides by mean(y)).
    """
    model = FixedModel(preds=jnp.asarray([2.0, 3.0, 4.0]))
    model_input = BlankInput(
        y = jnp.asarray([1.0, 2.0, 3.0])
    )
    loss = loss_fn(model=model, model_input=model_input)
    assert jnp.isfinite(loss)
    assert float(loss) > 0.0


@pytest.mark.parametrize("loss_fn", SYMMETRIC_METRICS)
def test_point_metric_symmetric(loss_fn):
    """
    swapping preds and obs gives the same loss
    """
    a = jnp.asarray([1.0, 2.0, 3.0])
    b = jnp.asarray([2.0, 4.0, 5.0])
    forward = loss_fn(model=FixedModel(preds=a), model_input=BlankInput(y=b))
    backward = loss_fn(model=FixedModel(preds=b), model_input=BlankInput(y=a))
    assert float(forward) == pytest.approx(float(backward))



## tests for specific loss functions

def test_mse_zero():
    """
    perfect prediction gives zero MSE
    """
    y = jnp.array([1.0, 2.0, 3.0])
    loss = mse_loss(model=BlankModel(), model_input=BlankInput(y=y))
    assert float(loss) == 0.0


def test_mse_nonzero():
    """
    hand made value: predicting zeros against [1, 2, 3]
    squared errors are [1, 4, 9], so the MSE is 14/3
    """
    pred = jnp.zeros(3)
    target = jnp.array([1.0, 2.0, 3.0])
    loss = mse_loss(model=FixedModel(preds=pred), model_input=BlankInput(y=target))

    expected = jnp.mean(jnp.array([1.0, 4.0, 9.0]))
    assert float(loss) == pytest.approx(float(expected))



def test_gaussian_nll_zero():
    """
    Gaussian NLL has a image of zero at mean=input and log_var = 0

    """
    y = jnp.asarray([1.0, 2.0, 3.0])
    # take in tuple ( y, 0's)  , second entry is log_var
    model = FixedModel(preds=(y, jnp.zeros_like(y)))
    model_input = BlankInput(y=y) # seriesdata of y
    # log_var = [0,0,0]
    # meaan = y ,
    # l = 0.5 * mean (0 + 0^2 * exp(0)) = 0
    loss = nll_loss(model=model, model_input=model_input)
    assert float(loss) == 0.0


def test_gaussian_nll_known_value():
    """
    mean off by 1 everywhere, log_var = 0
    l = 0.5 * mean(0 + 1^2 * exp(0)) = 0.5
    """
    y = jnp.asarray([1.0, 2.0, 3.0])
    model = FixedModel(preds=(y + 1.0, jnp.zeros_like(y)))
    model_input = BlankInput(y=y)
    loss = nll_loss(model=model, model_input=model_input)
    assert float(loss) == pytest.approx(0.5)


def test_gaussian_nll_minimised_at_true_variance():
    """
    the loss is lowest at log_var = log(err^2):
    predicted variance equal to the squared error.
    nudging log_var either way must raise the loss.
    """
    r = 2.0
    y = jnp.asarray([1.0, 2.0, 3.0])
    mean = y + r
    model_input = BlankInput(y=y)

    def loss_at(log_var):
        model = FixedModel(preds=(mean, jnp.full_like(y, log_var)))
        return float(nll_loss(model=model, model_input=model_input))

    best = jnp.log(r**2)
    assert loss_at(best) < loss_at(best - 0.1)
    assert loss_at(best) < loss_at(best + 0.1)


def test_poisson_nll_minimised_at_truth():
    """
    the Poisson NLL is lowest when preds equal the observed counts.
    unlike MSE it is not zero there, so we compare against nearby predictions.
    """
    # the loss is mean(preds - y * log(preds)), with the log(y!) constant dropped.
    # per element, its slope in preds is 1 - y / preds, which is zero at preds = y,
    # so moving preds up or down from y must raise the loss.
    y = jnp.asarray([1.0, 2.0, 3.0])  # positive counts, so log(preds) is defined near y
    model_input = BlankInput(y=y)

    def loss_at(preds):
        # FixedModel returns preds regardless of input, so we control the prediction directly
        model = FixedModel(preds=preds)
        return float(poisson_nll_loss(model=model, model_input=model_input))

    # 10% over and 10% under the truth both lose to the truth itself
    assert loss_at(y) < loss_at(1.1 * y)
    assert loss_at(y) < loss_at(0.9 * y)


def test_poisson_nll_known_value():
    """
    y = preds = 1 everywhere gives exactly 1.
    """
    # each element is preds - y * log(preds) = 1 - 1 * log(1) = 1 - 0 = 1,
    # and the mean of [1, 1, 1] is 1.
    # log(1) is exactly 0 in floating point, so exact == is safe here.
    y = jnp.ones(3)
    model = FixedModel(preds=jnp.ones(3))
    model_input = BlankInput(y=y)
    loss = poisson_nll_loss(model=model, model_input=model_input)
    assert float(loss) == 1.0


def test_poisson_nll_clips_nonpositive_preds():
    """
    preds of 0, or negative, still give a finite loss because of the eps clip.
    """
    # without the clip, log(0) is -inf and log(negative) is nan.
    # the loss replaces preds with max(preds, eps), eps = 1e-8, before taking the log,
    # so both cases become log(1e-8), roughly -18.4, which is finite.
    y = jnp.asarray([1.0, 2.0, 3.0])
    model_input = BlankInput(y=y)

    zero_loss = poisson_nll_loss(model=FixedModel(preds=jnp.zeros(3)), model_input=model_input)
    negative_loss = poisson_nll_loss(model=FixedModel(preds=-jnp.ones(3)), model_input=model_input)

    assert jnp.isfinite(zero_loss)
    assert jnp.isfinite(negative_loss)
    # both are clipped to the same eps, so they give the same loss
    assert float(zero_loss) == float(negative_loss)


## combined loss

def test_combined_loss_is_weighted_sum():
    """
    two mse terms with weights 1 and 2 give 3 x mse
    """
    # zeros against [1, 2, 3]: squared errors [1, 4, 9], mse = 14/3, total = 14
    model = FixedModel(preds=jnp.zeros(3))
    model_input = BlankInput(y=jnp.asarray([1.0, 2.0, 3.0]))

    combined = CombinedLoss(terms=[
        {"fn": "mse", "weight": 1.0},
        {"fn": "mse", "weight": 2.0},
    ])
    total = combined(model=model, model_input=model_input)
    single = mse_loss(model=model, model_input=model_input)

    assert float(total) == pytest.approx(3.0 * float(single))


## compartment simplex regulariser

class Solution(eqx.Module):
    # stands in for the diffrax solution: the regulariser only reads .ys
    ys: jnp.ndarray

class SimplexModel(eqx.Module):
    # stands in for a compartment model: the regulariser only reads .N and calls .solve
    N: float
    ys: jnp.ndarray
    def solve(self, model_input, args=None):
        return Solution(ys=self.ys)


def test_compartment_simplex_zero_when_conserved():
    """
    every time step's compartments sum to N, so the penalty is exactly 0
    """
    # rows are time steps, columns are compartments (e.g. S, I, R); each row sums to 10
    ys = jnp.asarray([[6.0, 3.0, 1.0],
                      [5.0, 4.0, 1.0]])
    model = SimplexModel(N=10.0, ys=ys)
    loss = compartment_simplex_reg(model=model, model_input=BlankInput(y=jnp.zeros(2)))
    assert float(loss) == 0.0


def test_compartment_simplex_known_value_when_violated():
    """
    rows summing to 11 and 9 with N = 10 give residuals +0.1 and -0.1,
    so the penalty is mean(0.01, 0.01) = 0.01
    """
    ys = jnp.asarray([[7.0, 3.0, 1.0],
                      [4.0, 4.0, 1.0]])
    model = SimplexModel(N=10.0, ys=ys)
    loss = compartment_simplex_reg(model=model, model_input=BlankInput(y=jnp.zeros(2)))
    assert float(loss) > 0.0
    assert float(loss) == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# L1 / L2 weight regularisers
# They penalise the dynamics networks only: every eqx.nn.Linear weight outside
# model.predictor. The prediction map's networks (e.g. log_var_net) and noise
# parameters (log_r, log_sigma) must not be shrunk towards 0.
# ---------------------------------------------------------------------------

class RegModel(eqx.Module):
    """Local double: one dynamics network (nn) and a predictor that has its own network."""
    nn: eqx.nn.MLP
    predictor: eqx.nn.MLP


def _reg_model(predictor_seed: int) -> RegModel:
    return RegModel(
        nn=eqx.nn.MLP(in_size=3, out_size=1, width_size=4, depth=1,
                      key=jax.random.PRNGKey(0)),
        predictor=eqx.nn.MLP(in_size=3, out_size=1, width_size=4, depth=1,
                             key=jax.random.PRNGKey(predictor_seed)),
    )


@pytest.mark.parametrize("reg, per_weight", [
    (l1_weights_reg, jnp.abs),
    (l2_weights_reg, lambda w: w ** 2),
], ids=["l1", "l2"])
def test_weight_reg_is_scalar_sum_over_dynamics_weights(reg, per_weight):
    """The penalty is one number: the sum over the dynamics network's weights (biases
    excluded), with nothing from the predictor's network."""
    model = _reg_model(predictor_seed=1)

    penalty = reg(model, None)

    expected = sum(jnp.sum(per_weight(layer.weight)) for layer in model.nn.layers)
    assert jnp.shape(penalty) == ()
    assert jnp.allclose(penalty, expected)


@pytest.mark.parametrize("reg", [l1_weights_reg, l2_weights_reg], ids=["l1", "l2"])
def test_weight_reg_ignores_predictor(reg):
    """Changing only the predictor's weights leaves the penalty unchanged."""
    assert jnp.allclose(reg(_reg_model(predictor_seed=1), None),
                        reg(_reg_model(predictor_seed=2), None))


# ---------------------------------------------------------------------------
# Count / positive likelihoods, checked against scipy (an independent
# implementation; scipy can't be used in the loss itself, it has no gradients)
# ---------------------------------------------------------------------------

class NoiseModel(eqx.Module):
    """Local double: returns fixed (preds, log noise parameter), like a noise wrapper."""
    preds: jnp.ndarray
    log_param: jnp.ndarray
    def __call__(self, model_input, args=None):
        return self.preds, self.log_param


def test_neg_binom_matches_scipy():
    """neg_binom is the mean negative binomial NLL with mean preds and dispersion r."""
    import numpy as np
    import scipy.stats as st
    obs, mu, r = np.array([0., 3., 40., 900.]), np.array([1., 5., 30., 1000.]), 5.0
    model = NoiseModel(jnp.asarray(mu), jnp.log(r))

    expected = -np.mean(st.nbinom.logpmf(obs, r, r / (r + mu)))

    # rtol 1e-3: float32 gammaln of large counts (~900) loses ~4 digits to cancellation,
    # the same for jax's nbinom and the handwritten formula; float64 scipy is the reference
    assert jnp.allclose(negative_binomial_loss(model, BlankInput(jnp.asarray(obs))),
                        expected, rtol=1e-3)


def test_lognormal_nll_matches_scipy():
    """lognormal_nll is the mean log-normal NLL with median preds and noise scale sigma."""
    import numpy as np
    import scipy.stats as st
    obs, mu, sigma = np.array([1., 5., 20.]), np.array([2., 4., 30.]), 0.5
    model = NoiseModel(jnp.asarray(mu), jnp.log(sigma))

    expected = -np.mean(st.lognorm.logpdf(obs, sigma, scale=mu))

    assert jnp.allclose(lognormal_nll_loss(model, BlankInput(jnp.asarray(obs))),
                        expected, rtol=1e-5)


# ---------------------------------------------------------------------------
# deriv_nn_reg: smoothness of the NN output along the solved trajectory
# (Schmid et al. 2026, eq. 12, with a mean instead of a sum)
# ---------------------------------------------------------------------------

class TimedSolution(eqx.Module):
    """Stands in for the diffrax solution: deriv_nn_reg reads .ts and .ys."""
    ts: jnp.ndarray
    ys: jnp.ndarray


class NNOutputModel(eqx.Module):
    """Local double of a UDE: solve() gives fixed time points, evaluate_nn_output gives
    two corrections, 3*t and t**2."""
    def solve(self, model_input, args=None):
        ts = jnp.array([0.0, 1.0, 3.0])          # uneven spacing on purpose
        return TimedSolution(ts=ts, ys=jnp.zeros((3, 4)))

    def evaluate_nn_output(self, ts, zs):
        return jnp.stack([3.0 * ts, ts ** 2], axis=-1)    # (T, n_active)


def test_deriv_nn_reg_known_value():
    """Finite-difference slopes divided by the actual time steps, squared, averaged over
    time and corrections: 3*t has slopes [3, 3]; t**2 at t = 0, 1, 3 has slopes
    [1/1, 8/2] = [1, 4]; mean of [9, 9, 1, 16] = 8.75."""
    penalty = deriv_nn_reg(NNOutputModel(), None)

    assert jnp.shape(penalty) == ()
    assert jnp.allclose(penalty, 8.75)


def test_deriv_nn_reg_needs_a_ude():
    """A model without evaluate_nn_output (e.g. MlpNode) gets a clear error, not an
    AttributeError from deep inside the call."""
    with pytest.raises(AttributeError, match="deriv_nn_reg needs a UDE"):
        deriv_nn_reg(BlankModel(), None)


@pytest.mark.parametrize("metric", POINT_METRICS + [poisson_nll_loss],
                         ids=lambda f: f.__name__)
def test_point_metrics_use_mean_of_noise_map_output(metric):
    """Noise maps return (mean, noise parameter); every point metric scores the mean only
    (_point_prediction), so it equals the metric on the mean. Needed for the RMSE column
    in the training printout and for an mse warm-up stage on a wrapped model."""
    obs  = jnp.array([1.0, 2.0, 4.0])
    mean = jnp.array([2.0, 2.0, 1.0])

    wrapped = metric(NoiseModel(mean, jnp.log(5.0)), BlankInput(obs))
    plain   = metric(FixedModel(mean), BlankInput(obs))

    assert jnp.allclose(wrapped, plain)


# ---------------------------------------------------------------------------
# Count likelihoods need raw counts (check at startup in train_orchestrator)
# ---------------------------------------------------------------------------

def _data_cfg(y_scaler: str, observation_space: str = "counts"):
    from omegaconf import OmegaConf
    return OmegaConf.create({"modelling_space": {"y_scaler": y_scaler,
                                                 "observation_space": observation_space}})


def _combined(*fns):
    from omegaconf import OmegaConf
    return OmegaConf.create({"_target_": "src.training.loss_functions.CombinedLoss",
                             "terms": [{"fn": f, "weight": 1.0} for f in fns]})


@pytest.mark.parametrize("loss_cfg", [
    "neg_binom",
    "poisson_nll",
    _combined("neg_binom", "l2_reg"),
], ids=["negbin", "poisson", "combined-negbin"])
def test_count_loss_on_fractions_raises(loss_cfg):
    """neg_binom / poisson_nll on cases / population fail at startup, also inside a
    CombinedLoss (the losses undo the y_scaler, not the population division)."""
    with pytest.raises(ValueError, match="needs event counts"):
        check_counts_for_count_loss(loss_cfg, _data_cfg("identity", "fractions"))


@pytest.mark.parametrize("loss_cfg, data_cfg", [
    ("neg_binom", _data_cfg("max")),
    (_combined("poisson_nll", "l1_reg"), _data_cfg("identity")),
    ("mse", _data_cfg("max", "fractions")),
], ids=["negbin-max", "combined-poisson-identity", "mse-fractions"])
def test_count_check_passes_on_counts_or_other_losses(loss_cfg, data_cfg):
    """Counts under any y_scaler, or a loss that is not a count likelihood, pass."""
    check_counts_for_count_loss(loss_cfg, data_cfg)


class ScaledNoiseModel(eqx.Module):
    """Local double: like NoiseModel, plus the target_scaler a BaseODE carries."""
    preds: jnp.ndarray
    log_param: jnp.ndarray
    target_scaler: Any
    def __call__(self, model_input, args=None):
        return self.preds, self.log_param


@pytest.mark.parametrize("loss", [negative_binomial_loss, poisson_nll_loss],
                         ids=["negbin", "poisson"])
def test_count_loss_same_under_max_scaling(loss):
    """With y_scaler max the count losses de-scale to event counts first, so they give
    the same value as on raw counts."""
    from src.data.data_scalings import MaxScaler, IdentityScaler
    obs, mu = jnp.array([0., 3., 40., 900.]), jnp.array([1., 5., 30., 1000.])
    scaler = MaxScaler.fit(obs)

    raw    = loss(ScaledNoiseModel(mu, jnp.log(5.0), IdentityScaler()), BlankInput(obs))
    scaled = loss(ScaledNoiseModel(scaler.transform(mu), jnp.log(5.0), scaler),
                  BlankInput(scaler.transform(obs)))

    assert jnp.allclose(raw, scaled, rtol=1e-5)
