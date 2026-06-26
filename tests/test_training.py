# tests
import jax.numpy as jnp
import equinox as eqx
# local
from src.training.loss_functions import mse_loss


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