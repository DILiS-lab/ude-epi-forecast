"""
This module generates a neural ode;
    dy/dt = f_v    where the vector field on the rhs is given by f_v() =  MLP().

NN choices (width, depth, archoitecture, ...) in configs/architecture/mlp.yaml
Can also use a probablistic prediction map (mlp_uq)

NOTE this module is designed to work MLPs not CNNs
"""
# pylint: disable=trailing-whitespace
from typing import Any, Optional
from collections.abc import Callable
import jax
from jaxtyping import Float, Array
import hydra
import equinox as eqx
from omegaconf import DictConfig
# local imports
from src.data.data_structures import SeriesData
from src.data.data_scalings import DataScaler
from src.models.base_ode import BaseODE
from src.models.model_utils.nn_utils import make_nn_input

NNFn = Callable[[Float[Array, "..."]], Float[Array, "..."]]

class MlpNode(BaseODE):
    """
    Pure Neural ODE (NODE)

    dz/dt = alpha_nn * NN(t,z)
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
                noise_cfg: Optional[DictConfig] = None,
    ):
        """
        Build a Neural ODE: the base class (solver, z0, predictor), then the MLP

        Returns:
            None - sets nn, alpha_nn and the BaseODE fields

        Args:
            nn_cfg        - config block of the MLP
            integration   - config block ; solver, stepsize_controller, dt0 (time unit), max_steps
            prediction    - config block of the prediction map P: z -> y
            key           - JAX random key, split for the MLP, the predictor and z0
            model_input   - data window (training or forecast)
            init_strategy - config block of the z0 builder (old z0 path)
            z0_constraint - name of the z0 constraint, e.g. "no_constraint" (old z0 path)
            t_scale       - time scale, the solver runs in tau = t / t_scale
            N_model       - population from config in model units ( acted on by target_scaler)
            target_scaler - scaler of the observations (input data y)
            alpha_nn      - scale of the MLP output
            autonomous    - true: MLP sees z only; false: MLP sees (t, z)
            transform_cfg - optional latent-space transform (not data transformation)
            ode_start     - unused, build_model passes it to every model
            noise_cfg     - noise wrapper around the prediction map (cfg.noise.wrapper);
                            None keeps the map as it is
        """

        del ode_start
        # no ODE prior on MLP: nothing to start (build_model passes it to every model)
        # for UDE see ude.py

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
            noise_cfg=noise_cfg,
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
        Pure NODE (MLP) vector field

        Returns:
            dzdt - alpha_nn * t_scale * NN(t, z), the derivative in scaled time tau
                   (the t_scale converts d/dt into d/dtau)

        Args:
            t    - time (scaled)
            z    - state at time t
            args - unused, kept so every model has the same vector_field signature
        """
        nn_in  = make_nn_input(t, z, self.autonomous)
        #nn_out = jnp.tanh(nn_out)
        nn_out = self.nn(nn_in)
        dzdt = self.alpha_nn * self.t_scale * nn_out
        return dzdt
