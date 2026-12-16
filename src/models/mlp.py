"""
This module generates a neural ode;
    dy/dt = f_v    where the vector field on the rhs is given by f_v() =  MLP().

NN choices (width, depth, archoitecture, ...) in configs/architecture/mlp.yaml

NOTE this module is designed to work MLPs not CNNs
"""
# pylint: disable=trailing-whitespace
from typing import Any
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

    # which features the MLP sees (make_nn_input): 'time', 'full_state', 'normalized_state'
    # or 'fourier_time'; ignored when autonomous
    nn_input_mode: str = eqx.field(static=True)
    # periods in days for nn_input_mode="fourier_time"; None otherwise
    periods: tuple[float, ...] | None = eqx.field(static=True)

    def __init__(self,
                nn_cfg: DictConfig,
                integration: DictConfig,
                prediction : DictConfig,
                key: jax.Array,
                model_input: SeriesData,
                t_scale: float,
                N_model: float,
                target_scaler: DataScaler,
                init_strategy: str | None = None,
                z0_constraint: str | None = None,
                alpha_nn: float = 1.0,
                autonomous: bool = False,
                nn_input_mode: str = "full_state",
                periods: tuple | None = None,
                kinetic_start: dict[str, float] | None = None,
                z0_cfg: DictConfig | None = None,
                state_names: tuple | None = None,
                z0_start: dict[str, float] | None = None,
                noise: eqx.Module | None = None,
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
            autonomous    - true: MLP sees z only; false: MLP sees the nn_input_mode features
            nn_input_mode - 'time', 'full_state', 'normalized_state' or 'fourier_time'
                            (see make_nn_input); in_size follows it via the nn_in_size resolver
            periods       - periods in days, only for nn_input_mode='fourier_time'
            kinetic_start - unused, build_model passes it to every model
            z0_cfg        - per-compartment z0 config block (new z0 path), None for the old path
            state_names   - compartment order, needed with z0_cfg (a NODE has one: [x])
            z0_start      - unused, build_model passes it to every model
        """
        del kinetic_start , z0_start
        # no ODE prior on MLP: nothing to start (build_model passes it to every model)
        # for UDE see ude.py

        # split key : model & z0
        key_nn, key_pred, key_z0 = jax.random.split(key, 3)

        # initialise base class BASENode
        super().__init__(
            integration=integration,
            prediction=prediction,
            autonomous=autonomous,
            t_scale=t_scale,
            target_scaler=target_scaler,
            N_model=N_model,
            key_z0=key_z0,
            key_pred=key_pred,
            model_input=model_input,
            init_strategy=init_strategy,
            z0_constraint=z0_constraint,
            z0_cfg=z0_cfg,
            state_names=state_names,
            noise=noise,
        )
        # dynamics scale
        self.alpha_nn = float(alpha_nn)
        self.nn_input_mode = str(nn_input_mode)
        self.periods = None if periods is None else tuple(float(p) for p in periods)
        self.nn = hydra.utils.instantiate(nn_cfg, key=key_nn)

    def nn_input(self,
                 t: Float[Array, ""],
                 z: Float[Array, "D"],
                 ) -> Float[Array, "..."]:
        """
        The input vector the MLP sees at (t, z), as in UDE.nn_input

        Returns:
            nn_input - see make_nn_input for its length in each nn_input_mode

        Args:
            t - current model time (rescaled)
            z - current state vector, shape (D,)
        """
        # t_scale and periods are only read in fourier_time mode
        fourier = {}
        if self.nn_input_mode == "fourier_time":
            fourier = {"t_scale": self.t_scale, "periods": self.periods}
        return make_nn_input(t, z, self.autonomous,
                             nn_input_mode=self.nn_input_mode,
                             N=self.N,
                             **fourier)

    def vector_field(self,
                    t: Float[Array, ""],
                    z: Float[Array, "D"],
                    args: Any | None = None,
                    ) -> Float[Array, "D"]:
        """
        Pure NODE (MLP) vector field

        Returns:
            dzdt - alpha_nn * t_scale * NN(nn_input(t, z)), the derivative in scaled time tau
                   (the t_scale converts d/dt into d/dtau)

        Args:
            t    - time (scaled)
            z    - state at time t
            args - unused, kept so every model has the same vector_field signature
        """
        nn_in  = self.nn_input(t, z)
        #nn_out = jnp.tanh(nn_out)
        nn_out = self.nn(nn_in)
        dzdt = self.alpha_nn * self.t_scale * nn_out
        return dzdt
