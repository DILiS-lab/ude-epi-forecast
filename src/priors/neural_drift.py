"""
Pure neural drift term for use in NSDE and NS-UDE.
"""
# pylint: disable=invalid-name
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
from typing import Optional, Any
import jax
from jaxtyping import Float, Array
import equinox as eqx
import hydra
from omegaconf import DictConfig
from src.models.model_utils.nn_utils import make_nn_input

class NeuralDrift(eqx.Module):
    """
    Neural drift term: f_theta(t, z) for use as ODETerm in an SDE.
    Exposes derivs(t, z, args) to match the drift interface.
    """
    nn: eqx.Module
    t_scale: float = eqx.field(static=True)
    autonomous: bool = eqx.field(static=True)

    def __init__(self,
                 t_scale: float,
                 autonomous: bool,
                 nn_cfg: DictConfig,
                 key: jax.Array,
                 ):
        self.t_scale = ...
        self.autonomous = bool(autonomous)
        self.nn = hydra.utils.instantiate(nn_cfg, key=key)

    def derivs(self,
               t: Float[Array, ""],
               z: Float[Array, "D"],
               args: Optional[Any] = None,
               ) -> Float[Array, "D"]:
        """
        calculates NN(z)
        """
        nn_in = make_nn_input(t, z, self.autonomous)
        return self.nn(nn_in)
