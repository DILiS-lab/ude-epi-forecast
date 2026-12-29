"""
This module generates a neural ode;
    dy/dt = f_v    where the vector field on the rhs is given by f_v() =  MLP().

NN choices (width, depth, archoitecture, ...) in configs/architecture/mlp.yaml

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
from src.models.model_utils.nn_utils import make_nn_input, parse_nn_input_mode

NNFn = Callable[[Float[Array, "..."]], Float[Array, "..."]]

def latent_state_names(n_states: int) -> tuple[str, ...]:
    """
    Names of the NODE's latent states, as nn_input_mode uses them.

    Returns:
        names - ("z",) for one state, ("z1", "z2", ...) for several (z0 is the initial state)

    Args:
        n_states - number of latent states, the MLP's out_size
    """
    if n_states == 1:
        return ("z",)
    return tuple(f"z{i}" for i in range(1, n_states + 1))


class MlpNode(BaseODE):
    """
    Pure Neural ODE (NODE)

    dz/dt = alpha_nn * NN(t,z)
    """
    nn: NNFn  # nn

    # scaling for NN dynamics
    alpha_nn: float = eqx.field(static=True)

    # names of the latent states, e.g. ("z",) or ("z1", "z2")
    latent_names: tuple[str, ...] = eqx.field(static=True)
    # what the MLP sees: (name, option) pairs, e.g. (("t", "raw"), ("z", "raw"))
    nn_inputs: tuple[tuple[str, str], ...] = eqx.field(static=True)
    # periods in days for t: fourier; None otherwise
    periods: Optional[tuple[float, ...]] = eqx.field(static=True)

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
                nn_input_mode: DictConfig,
                periods: Optional[tuple] = None,
                alpha_nn: float = 1.0,
                autonomous: bool = False,
                kinetic_start: dict[str, float] | None = None,
                z0_start: dict[str, float] | None = None,
                noise: Optional[eqx.Module] = None,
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
            nn_input_mode - what the MLP sees, name -> option, e.g. {t: raw, z: raw}; z only takes raw
            periods       - periods in days, only read for t: fourier
            alpha_nn      - scale of the MLP output
            autonomous    - must be False: leave t out of nn_input_mode instead
            kinetic_start - unused, build_model passes it to every model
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
            noise=noise,
        )
        # dynamics scale
        self.alpha_nn = float(alpha_nn)

        self.latent_names = latent_state_names(int(nn_cfg.out_size))

        # what the MLP sees
        if autonomous:
            raise ValueError("autonomous: true is not used by a NODE, "
                             "leave t out of nn_input_mode instead")
        self.nn_inputs = parse_nn_input_mode(nn_input_mode, self.latent_names)
        if any(name != "t" and option != "raw" for name, option in self.nn_inputs):
            raise ValueError("the state of a NODE only takes raw, it is not a number of people")
        self.periods = None if periods is None else tuple(float(p) for p in periods)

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
        nn_in = make_nn_input(t, z,
                              nn_inputs=self.nn_inputs,
                              state_names=self.latent_names,
                              t_scale=self.t_scale,
                              periods=self.periods)
        #nn_out = jnp.tanh(nn_out)
        nn_out = self.nn(nn_in)
        dzdt = self.alpha_nn * self.t_scale * nn_out
        return dzdt
