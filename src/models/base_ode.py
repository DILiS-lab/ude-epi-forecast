"""
Base class for all ODE/UDE models.

Holds shared infrastructure (solver, predictor, time/population scalings,
constraints) and trainable initial integation condition.
Optional latent transform.
Subclassses implement vector_field().


solve	run the ODE	z0 → states on every grid day
prediction	map states to what is measured	states → daily predictions
predict_obs	pick what was observed	daily predictions → observation days
__call__	chain the three, used in training	data window → observation-day predictions
train	train_orchestrator on the training window (AbstractModel)
forecast	solve + prediction + predict_obs on the full window (AbstractModel)

"""
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
from typing import Any, Optional
from abc import abstractmethod
from collections.abc import Callable
from omegaconf import DictConfig, OmegaConf
import hydra
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import diffrax as dfx
import equinox as eqx
# local imports
from src.data.data_structures import ExpData, SeriesData
from src.data.data_scalings import DataScaler, IdentityScaler, MaxScaler
from src.models.model_utils.z0_constraints import z0_constraints_factory
from src.models.model_utils.initial_integration_condition import (check_z0_config, assemble_z0,
                                                                    MassConservation)
from src.models.model_utils.model_transform import ModelTransform
from src.models.model_utils.observation_models import ObservationModel
from src.models.abstract_model import AbstractModel, Forecast

PredictorFn = Callable[..., Float[Array, "T"]]


class BaseODE(AbstractModel):
    """
    Base class for ODE/UDE models: solver infrastructure, trainable z0_free,
    Subclass and implement vector_field().
    """
    # data scalings
    t_scale: float = eqx.field(static=True)
    target_scaler: DataScaler = eqx.field(static=True)
    # population
    N: float = eqx.field(static=True)

    # choice of prediction map
    predictor: PredictorFn

    # integration parameters
    dt0: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    solver: dfx.AbstractSolver
    step_control: dfx.AbstractStepSizeController

    # z0 constraint factory (old z0 path), None on the new path
    constraints_fn: Optional[Callable] = eqx.field(static=True)

    # Bool for whether vector field is autonomous (f(z)) or non-autonomous (f(t,z))
    autonomous: bool = eqx.field(static=True)

    # args
    default_args: Any = eqx.field(static=True)

    # trainable latent initial state (old z0 path), None on the new path
    z0_free: Optional[Float[Array, "..."]]
    # new z0 path, None on the old path:
    # {name: IntegrationInitialCondition | MassConservation} from the z0 config block
    z0_params: Optional[dict]
    # compartment order of the prior, sets the order of z0
    state_names: Optional[tuple] = eqx.field(static=True)
    # people -> model units, e.g. 1 / max_val for the max scaler
    z0_scale: Optional[float] = eqx.field(static=True)
    # optional latent-space transform
    transform: Optional[ModelTransform] = eqx.field(static=True)
    # optional observation (noise) model p(y | prediction), trained with the obs_nll loss;
    # None for point-prediction training (mse, ...). Trainable: its own optimizer group "noise"
    noise: Optional[ObservationModel]

    def __init__(self,
                integration: DictConfig,
                prediction: DictConfig,
                key_z0: jax.Array,
                model_input: SeriesData,
                init_strategy: Optional[DictConfig],
                z0_constraint: Optional[str],
                t_scale: float,
                N_model: float,
                target_scaler: DataScaler,
                z0_cfg : Optional[DictConfig] = None,
                state_names: Optional[tuple] = None,
                autonomous: bool = False,
                transform_cfg: Optional[DictConfig] = None,
                key_pred: Optional[jax.Array] = None,
                z0_start: dict[str, float] | None = None,
                noise: Optional[ObservationModel] = None,
                 ):
        """
            Builds the parts every model shares: solver, predictor, scalings, z0.
            The subclass (MlpNode, UDE) adds its vector field.

        Returns:
            None - sets the BaseODE fields

        Args:
            integration   - config block ; solver, stepsize_controller, dt0 (time unit), max_steps
            prediction    - config block of the prediction map P: z -> y
            model_input   - data window (training or forecast)
            init_strategy - config block of the z0 builder (old z0 path)
            z0_constraint - name of the z0 constraint, e.g. "no_constraint" (old z0 path)
            t_scale       - time scale, the solver runs in tau = t / t_scale
            N_model       - population from config in model units ( acted on by target_scaler)
            target_scaler - scaler of the observations (input data y)
            autonomous    - true: MLP sees z only; false: MLP sees (t, z)
            transform_cfg - optional latent-space transform (not data transformation)
            key_z0        - JAX random key for z0
            key_pred      - JAX random key for the predictor, None if it has no parameters
            z0_cfg        - per-compartment z0 config block (new z0 path), None for the old path
            state_names   - compartment order of the prior, needed with z0_cfg
            noise         - observation model (src/models/model_utils/observation_models.py),
                            None for point-prediction training
        """
        self.noise = noise
        self.autonomous = bool(autonomous)
        self.default_args = None
        self.predictor = hydra.utils.instantiate(prediction, key=key_pred)
        # key_pred has default of None

        self.t_scale = float(t_scale)
        self.target_scaler = target_scaler
        self.N = float(N_model)

        # NOTE: dt0 is configured in [time units];
        # the solver can be in scaled time
        # tau = [time_array] / t_scale
        # where t_scale = max(time array)
        self.dt0 = float(integration.dt0) / self.t_scale
        self.max_steps = int(integration.max_steps)
        self.solver = hydra.utils.instantiate(integration.solver)
        self.step_control = hydra.utils.instantiate(integration.stepsize_controller)

        resolved = None
        if transform_cfg is not None:
            resolved = OmegaConf.to_container(transform_cfg, resolve=True)
        self.transform = None if resolved is None else hydra.utils.instantiate(transform_cfg)

        # z0: exactly one of the two paths
        # new: z0 config block, one entry per compartment
        # old: init_strategy builder + z0_constraint
        if z0_cfg is not None and init_strategy is not None:
            raise ValueError("give either a z0 config block or init_strategy, not both "
                             "(set the other to null, e.g. priors.init_strategy=null)")
        if z0_cfg is None and init_strategy is None:
            raise ValueError("no z0: give a z0 config block or init_strategy")

        if z0_cfg is not None:  # new way
            self._init_z0_params(z0_cfg, state_names, key_z0, z0_start)
        else:
            self.z0_params = None
            self.state_names = None
            self.z0_scale = None
            self.constraints_fn = z0_constraints_factory(z0_constraint)
            builder: Callable = hydra.utils.instantiate(init_strategy)
            self.z0_free = jnp.asarray(
                builder(model_input, key=key_z0, N_model=float(N_model)), dtype=jnp.float32)

    def _init_z0_params(self,
                        z0_cfg: DictConfig,
                        state_names: Optional[tuple],
                        key_z0: jax.Array,
                        z0_start : dict[str, float]| None = None,
                        ) -> None:
        """
        New z0 path: build one initial condition per compartment from the z0 config block

        Returns:
            None - sets z0_params, state_names, z0_scale; z0_free and constraints_fn are None

        Args:
            z0_cfg      - z0 config block {name: {_target_, value, ...}}, values in people
            state_names - compartment order of the prior
            key_z0      - JAX random key, one split per compartment
        """
        if state_names is None:
            raise ValueError("a z0 config block needs state_names from the prior")

        # values are in people: converting to model units is a single multiplication,
        # only true for scalers without an offset
        if not isinstance(self.target_scaler, (IdentityScaler, MaxScaler)):
            raise ValueError(f"the z0 config block needs an identity or max scaler, "
                             f"got {type(self.target_scaler).__name__}")

        self.state_names = tuple(state_names)
        self.z0_scale = float(self.target_scaler.transform(1.0))      # people -> model units
        population = float(self.target_scaler.inverse_transform(self.N))  # N in people

        # one key per compartment that can draw (not the mass conservation one), numbered in
        # state_names order so the dict order doesn't matter, e.g. SEIR: E -> 0, I -> 1, R -> 2.
        # Same numbering as the old constructors (seir_random_uniform: key_E0, key_I0 = split(key_z0, 2)),
        # so a start_dist that copies an old constructor draws the same E0, I0 for the same seed
        # (JAX split: key i is the same whatever the number of splits)
        drawing = [name for name in self.state_names
                   if name in z0_cfg
                   and not issubclass(hydra.utils.get_class(z0_cfg[name]._target_), MassConservation)]
        keys = dict(zip(drawing, jax.random.split(key_z0, max(len(drawing), 1))))

        # the job's start from the multistart table, e.g. {"E": 21.3}; entries without one
        # (and every entry in a single run) keep their yaml value; the config is never changed
        if z0_start is None:
            z0_start = {}
        self.z0_params = {
            name: hydra.utils.instantiate(entry, key=keys.get(name),
                                          **({"value": z0_start[name]} if name in z0_start else {}))
            for name, entry in z0_cfg.items()
        }
        check_z0_config(self.z0_params, self.state_names, population)

        self.z0_free = None
        self.constraints_fn = None

    @property
    def z0_phys(self) -> Float[Array, "D"]:
        """
        Initial state before any latent transform, from whichever z0 path is set

        Returns:
            z0_phys - initial state in model units, shape (D,)
        """
        if self.z0_params is not None:
            return assemble_z0(self.z0_params, self.state_names, self.N, self.z0_scale)
        return self.constraints_fn(self.z0_free, self.N, self.target_scaler)

    @property
    def z0(self) -> Float[Array, "D"]:
        """Enforces constraints; encodes into latent space if a transform is configured.

        Returns:
            z0 - initial state in model units (latent if transform), shape (D,)
        """
        z0_phys = self.z0_phys
        if self.transform is None:
            return z0_phys
        return self.transform.encode(z0_phys)

    @abstractmethod
    def vector_field(self,
                     t: Any,
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        """
        Any subclass must declare a vector field

        Returns:
            dzdt - derivative of the state in scaled time tau, shape (D,)

        Args:
            t    - time (scaled)
            z    - state at time t
            args - optional extra inputs, passed through by diffrax
        """
        raise NotImplementedError

    def solve(self,
              *,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> dfx.Solution:
        """
        Returns a diffrax Solution object, saved on the window's solver grid.

        The solve starts at grid_ts[0] (the first training observation, where z0 sits)
        and saves at every grid point, including days without observations.
        predict_obs reads the predictions off at the observation days.

        Args:
            model_input - data window; only its grid grid_ts is used (save times)
            args- optional extra inputs for vector_field, default_args if None

        Returns:
            sol - Diffrax solution, sol.ts = grid_ts, sol.ys shape (G, D)


        """
        grid_ts = model_input.grid_ts
        if args is None:
            args = self.default_args

        if grid_ts.ndim == 2 and grid_ts.shape[1] == 1:
            grid_ts = jnp.squeeze(grid_ts, axis=1)

        sol = dfx.diffeqsolve(
            terms=dfx.ODETerm(self.vector_field),
            solver=self.solver,
            t0=grid_ts[0],
            t1=grid_ts[-1],
            dt0=self.dt0,
            y0=self.z0,
            args=args,
            saveat=dfx.SaveAt(ts=grid_ts),
            stepsize_controller=self.step_control,
            adjoint=dfx.RecursiveCheckpointAdjoint(),  # used to be Direct adjoint
            max_steps=int(self.max_steps),
        )
        return sol

    def prediction(self,
                   ts: Float[Array, "G"],
                   zs: Float[Array, "G D"],
                   args: Optional[Any] = None,
                   ) -> Float[Array, "G"]:
        """
        Optional latent transform then calls the predictor.

        Args:
            ts - time array
            zs - latent states (Compartments)
            args - optional

        Returns:
            preds - Array of prediction
        """
        if self.transform is None:
            zs_phys = zs
        else:
            zs_phys = jax.vmap(self.transform.decode)(zs)
        return self.predictor(ts, zs_phys, self, args)

    def predict_obs(self,
                    preds_grid: Float[Array, "G"],
                    model_input: SeriesData,
                    ) -> Float[Array, "T"]:
        """
        Reads the grid predictions off at the observation days.

        The one place that turns grid predictions into observation-day predictions;
        __call__ (training) and the post-run analysis both use it, so the loss and the
        saved metrics see the same values.

        Args:
            preds_grid  - prediction on every grid day, from prediction(sol.ts, sol.ys)
            model_input - data window; its obs_end picks the observation days

        Returns:
            preds - predictions at the observation days, shape (T,),
                    or (mean, log_var) for the heteroscedastic (UQ) predictor

        Example:
            grid days 0..9, obs_end = [0, 1, 2, 7, 8, 9] -> preds_grid[[0, 1, 2, 7, 8, 9]]
        """
        # tree.map so the UQ pair (mean, log_var) is selected the same way
        return jax.tree.map(lambda a: a[model_input.obs_end], preds_grid)

    @eqx.filter_jit
    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        """
        output = pred(model(input))

        Args:
            model_input - data window; its grid is solved, its obs_end picks the days
            args - optional extra inputs for vector_field and the predictor

        Return:
            prediction - predicted observations at the times of model_input, shape (T,)
        """
        sol = self.solve(model_input=model_input, args=args)
        # prediction map once on the whole grid
        # predict_obs only picks the observation days
        preds_grid = self.prediction(sol.ts, sol.ys, args)
        return self.predict_obs(preds_grid, model_input)

    def train(self,
              cfg: DictConfig,
              exp_data: ExpData,
              *,
              log_callback: Optional[Callable] = None,
              ) -> tuple["BaseODE", dict[str, Any]]:
        """
        Trains on the training window with train_orchestrator (gradient descent, cfg.training).

        Args:
            cfg          - full config
            exp_data     - ExpData from build_exp_data; trains on exp_data.training
            log_callback - optional per-epoch logger, called as (row, step)

        Returns:
            model   - trained model
            history - per-epoch columns (train/loss, train/rmse, model/..., ...)
        """
        # imported here: src.training imports src.utils, which imports this module
        from src.training.train_orchestrator import train_orchestrator  # pylint: disable=import-outside-toplevel
        return train_orchestrator(cfg=cfg,
                                  model_input=exp_data.training,
                                  model=self,
                                  log_callback=log_callback)

    def forecast(self, exp_data: ExpData) -> Forecast:
        """
        Solves on the full window's grid (train + forecast), applies the prediction map once on
        the whole grid and reads it off at the observation days (predict_obs, as in training).

        Args:
            exp_data - ExpData from build_exp_data

        Returns:
            forecast - Forecast(obs: observation days, grid_ts: solver grid, grid: every grid day)
        """
        full_input = exp_data.full_window
        sol = self.solve(model_input=full_input)
        preds_grid = self.prediction(sol.ts, sol.ys)
        preds = self.predict_obs(preds_grid, full_input)
        return Forecast(obs=preds, grid_ts=sol.ts, grid=preds_grid)
