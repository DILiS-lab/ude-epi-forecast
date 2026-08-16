# tests
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import equinox as eqx
import optax
import pytest
# local
from src.training.loss_functions import mse_loss
from src.training.train_step import train_step
from src.training.training_strategies import two_stage_freeze
from src.models.ude import UDE


class BlankInput(eqx.Module):
    y: jnp.ndarray

class BlankModel(eqx.Module):
    def __call__(self, model_input, args = None):
        return model_input.y


def test_mse_loss_zero():
    model = BlankModel()

    model_input = BlankInput(
        y = jnp.asarray([1.0, 2.0, 3.0])
    )
    loss = mse_loss(model=model, model_input=model_input)
    assert float(loss) == 0.0


def test_mse_loss_nonzero():
    class ZeroModel(eqx.Module):
        def __call__(self, model_input, args=None):
            return jnp.zeros_like(model_input.y)

    model = ZeroModel()
    model_input = BlankInput(y=jnp.array([1.0, 2.0, 3.0]))

    loss = mse_loss(model=model, model_input=model_input)

    expected = jnp.mean(jnp.array([1.0, 4.0, 9.0]))
    assert float(loss) == float(expected)


# ---------------------------------------------------------------------------
# two-stage freezing
#
# These use a toy stand-in rather than a real UDE so that a failure points at
# train_step's freeze logic and not at the model stack. The correction networks
# are genuine equinox.nn.MLPs though: their nested Linear layers and non-array
# activation field exercise the tree_map/tree_at recursion and the None leaves
# that a handmade flat module would never produce.
# ---------------------------------------------------------------------------


class ToyPrior(eqx.Module):
    """Stand-in for the ODE prior: one trainable kinetic parameter."""
    beta: jnp.ndarray


class ToyUDE(eqx.Module):
    """Prior plus correction networks, matching the field name train_step freezes."""
    prior: ToyPrior
    nn_corrections: tuple

    def __call__(self, model_input, args=None):
        del args
        x = model_input.y[:, None]
        correction = sum(jax.vmap(nn)(x)[:, 0] for nn in self.nn_corrections)
        return self.prior.beta * model_input.y + correction


class ToyBatch(eqx.Module):
    """Inputs and targets for the stand-in model."""
    y: jnp.ndarray
    target: jnp.ndarray


def _toy_loss(model, *, model_input, args=None):
    """MSE against the batch target; signature matches what train_step calls."""
    del args
    return jnp.mean((model(model_input) - model_input.target) ** 2)


def _nn_leaves(model):
    """Every trainable array in the correction networks."""
    return jtu.tree_leaves(eqx.filter(model.nn_corrections, eqx.is_array))


def _make_toy_setup(learning_rate=1e-2, seed=0):
    model = ToyUDE(
        prior=ToyPrior(beta=jnp.asarray(0.5)),
        nn_corrections=(
            eqx.nn.MLP(
                in_size=1,
                out_size=1,
                width_size=8,
                depth=2,
                activation=jax.nn.tanh,
                key=jax.random.PRNGKey(seed),
            ),
        ),
    )
    batch = ToyBatch(
        y=jnp.array([1.0, 2.0, 3.0]),
        target=jnp.array([2.0, 4.0, 6.0]),
    )
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    return model, batch, optimizer, opt_state


def test_freeze_from_first_step_holds_nn_fixed():
    """The two_stage.yaml case: freeze is on from epoch 0 with fresh optimizer state."""
    model, batch, optimizer, opt_state = _make_toy_setup()
    nn_before = _nn_leaves(model)
    beta_before = model.prior.beta

    for _ in range(100):
        model, opt_state, _ = train_step(
            model, opt_state, optimizer, _toy_loss,
            model_input=batch, freeze=("nn_corrections",),
        )

    for before, after in zip(nn_before, _nn_leaves(model)):
        assert jnp.array_equal(before, after)

    # guards a vacuous pass: if nothing trained at all the assertions above are free
    assert not jnp.array_equal(beta_before, model.prior.beta)


def test_freeze_holds_nn_fixed_after_momentum_is_seeded():
    """Freezing from step 0 leaves Adam's m and v at zero, so zeroing gradients
    alone already holds the NN still and proves nothing about momentum. Training
    unfrozen first seeds non-zero m, which is the case where zeroing the updates
    is what actually keeps the frozen parameters from drifting."""
    model, batch, optimizer, opt_state = _make_toy_setup()
    nn_initial = _nn_leaves(model)

    for _ in range(20):
        model, opt_state, _ = train_step(
            model, opt_state, optimizer, _toy_loss,
            model_input=batch, freeze=None,
        )

    nn_before = _nn_leaves(model)
    # the unfrozen phase must have moved the NN, or momentum is still zero
    assert any(not jnp.array_equal(a, b) for a, b in zip(nn_initial, nn_before))

    for _ in range(100):
        model, opt_state, _ = train_step(
            model, opt_state, optimizer, _toy_loss,
            model_input=batch, freeze=("nn_corrections",),
        )

    for before, after in zip(nn_before, _nn_leaves(model)):
        assert jnp.array_equal(before, after)


def test_unknown_freeze_target_raises():
    """The original bug: the strategy asked to freeze "nn" while the field was
    named nn_raw, and train_step skipped it without complaint."""
    model, batch, optimizer, opt_state = _make_toy_setup()

    # match on the guard's own wording: a bare getattr on a missing field also
    # raises AttributeError, so a loose match would pass without the guard
    with pytest.raises(AttributeError, match="freeze target"):
        train_step(
            model, opt_state, optimizer, _toy_loss,
            model_input=batch, freeze=("nn",),
        )


def test_two_stage_freeze_targets_a_real_ude_field():
    """Catches the mismatch at its source: the name the strategy emits has to be
    a field on the model it will be applied to."""
    before_switch = two_stage_freeze(state={"local_epoch": 0}, switch_epoch=10)
    for name in before_switch["freeze"]:
        assert name in UDE.__dataclass_fields__

    after_switch = two_stage_freeze(state={"local_epoch": 10}, switch_epoch=10)
    assert "freeze" not in after_switch
