"""
This module generates a neural ode;
    dy/dt = f_v    where the vector field on the rhs is given by f_v =  f_MLP.
"""
# pylint: disable=trailing-whitespace
from typing import Any, Optional
from collections.abc import Callable
import jax
from jaxtyping import Float, Array
import hydra
import equinox as eqx
from omegaconf import DictConfig
from src.data.data_structures import SeriesData
from src.data.data_scalings import DataScaler
from src.models.base_ode import BaseODE
from src.models.model_utils.nn_utils import make_nn_input

NNFn = Callable[[Float[Array, "..."]], Float[Array, "..."]]

class MlpNode(BaseODE):
    """
    Pure neural ODE  dz/dt = alpha_nn * NN(t,z)
    """
    nn: NNFn  # nn

    # scaling for NN dynamics
    alpha_nn: float = eqx.field(static=True)

    def __init__(self,
                nn_cfg: DictConfig,
                integration: DictConfig,
                prediction : DictConfig,
                key: jax.Array,
                model_input: SeriesData,
                init_strategy: str,
                z0_constraint: str,
                t_scale: float,
                N_model: float,
                target_scaler: DataScaler,
                alpha_nn: float = 1.0,
                autonomous: bool = False,
                transform_cfg: Optional[DictConfig]= None,
                ode_start: Optional[dict[str, float]] = None,
    ):
        del ode_start   # no ODE prior: nothing to start (build_model passes it to every model)
        # split key : model & z0
        key_nn, key_pred, key_z0 = jax.random.split(key, 3)

        # initialise base class BASENode
        super().__init__(
            integration=integration,
            prediction=prediction,
            autonomous=autonomous,
            transform_cfg=transform_cfg,
            t_scale=t_scale,
            target_scaler=target_scaler,
            N_model=N_model,
            key_z0=key_z0,
            key_pred=key_pred,
            model_input=model_input,
            init_strategy=init_strategy,
            z0_constraint=z0_constraint,
        )
        # dynamics scale
        self.alpha_nn = float(alpha_nn)
        self.nn = hydra.utils.instantiate(nn_cfg, key=key_nn)

    def vector_field(self,
                    t: Float[Array, ""],
                    z: Float[Array, "D"],
                    args: Optional[Any] = None,
                    ) -> Float[Array, "D"]:
        """
        Constructs a pure MLP-ODE vector field.
        Parameters
        -----------
        t: time
        z: state vector at time t
        args: unused placeholder for future compatibility
        """
        nn_in  = make_nn_input(t, z, self.autonomous)
        #nn_out = jnp.tanh(nn_out)
        nn_out = self.nn(nn_in)
        dzdt = self.alpha_nn * self.t_scale * nn_out
        return dzdt
