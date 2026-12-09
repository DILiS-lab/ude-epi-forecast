"""
pytests for loss functions

1. 0 in 0 out
2. finiteness for non-zero
3. shape testing
"""
import pytest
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

class GridInput(eqx.Module):
    # the regulariser reads the compartments at the observation days (obs_end)
    y: jnp.ndarray
    obs_end: jnp.ndarray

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
    loss = compartment_simplex_reg(model=model,
                                   model_input=GridInput(y=jnp.zeros(2), obs_end=jnp.arange(2)))
    assert float(loss) == 0.0


def test_compartment_simplex_uses_observation_days_only():
    """
    the solution is on the solver grid; only the rows at obs_end count. The middle row
    (an unobserved grid day) breaks the simplex, but is not an observation day
    """
    ys = jnp.asarray([[6.0, 3.0, 1.0],
                      [9.0, 9.0, 9.0],
                      [5.0, 4.0, 1.0]])
    model = SimplexModel(N=10.0, ys=ys)
    loss = compartment_simplex_reg(model=model,
                                   model_input=GridInput(y=jnp.zeros(2), obs_end=jnp.array([0, 2])))
    assert float(loss) == 0.0


def test_compartment_simplex_known_value_when_violated():
    """
    rows summing to 11 and 9 with N = 10 give residuals +0.1 and -0.1,
    so the penalty is mean(0.01, 0.01) = 0.01
    """
    ys = jnp.asarray([[7.0, 3.0, 1.0],
                      [4.0, 4.0, 1.0]])
    model = SimplexModel(N=10.0, ys=ys)
    loss = compartment_simplex_reg(model=model,
                                   model_input=GridInput(y=jnp.zeros(2), obs_end=jnp.arange(2)))
    assert float(loss) > 0.0
    assert float(loss) == pytest.approx(0.01)
