"""
Base class for all differential equations (ODE, NODE, UDE, NCDE, NSDE)

Contains common interfaces:
    -integration
    -initial condition
    -solving
    -prediction map
"""
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
from typing import Any, Optional, cast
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
from src.data.model_input import SeriesData
from src.data.data_scalings import DataScaler
from src.models.model_utils.z0_constraints import z0_constraints_factory
from src.models.model_utils.model_transform import ModelTransform

PredictorFn = Callable[..., Float[Array, "T"]]


class BaseDiffEq(eqx.Module):
    """
    Abstract base for all neural differential equations.
    Holds shared infrastructure: solver, predictor, time/population scalings, constraints_fn.
    Subclass with BaseODE (trainable z0_free) or NCDE variants (encoder-based z0).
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

    # z0 constraint factory
    constraints_fn: Callable = eqx.field(static=True)

    # Bool for whether vector field is autonomous (f(z)) or non-autonomous (f(t,z))
    autonomous: bool = eqx.field(static=True)

    # args
    default_args: Any = eqx.field(static=True)

    def __init__(self,
                *,
                integration: DictConfig,
                prediction: DictConfig,
                t_scale: float,
                N_model: float,
                target_scaler: DataScaler,
                z0_constraint: str,
                key_pred: Optional[jax.Array],
                autonomous: bool = False,
                 ):
        self.autonomous = bool(autonomous)
        self.default_args = None
        self.predictor = hydra.utils.instantiate(prediction, key=key_pred)
        self.t_scale = float(t_scale)
        self.target_scaler = target_scaler
        self.N = float(N_model)
        self.dt0 = float(integration.dt0)
        self.max_steps = int(integration.max_steps)
        self.solver = hydra.utils.instantiate(integration.solver)
        self.step_control = hydra.utils.instantiate(integration.stepsize_controller)
        self.constraints_fn = z0_constraints_factory(z0_constraint)

    @property
    @abstractmethod
    def z0(self) -> Float[Array, "..."]:
        raise NotImplementedError

    @abstractmethod
    def vector_field(self,
                     t: Any,
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        raise NotImplementedError

    @abstractmethod
    def solve(self,
              *,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> dfx.Solution:
        raise NotImplementedError

    def prediction(self,
                   ts: Float[Array, "T"],
                   zs: Float[Array, "T D"],
                   args: Optional[Any] = None,
                   ) -> Float[Array, "T"]:
        return self.predictor(ts, zs, self, args)

    @eqx.filter_jit
    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        sol = self.solve(model_input=model_input, args=args)
        ts = cast(Float[Array, "T"], sol.ts)
        zs = cast(Float[Array, "T D"], sol.ys)
        return self.prediction(ts, zs, args)


class BaseODE(BaseDiffEq):
    """
    ODE/UDE base: adds trainable z0_free with constraints and optional latent transform.
    """
    # trainable latent initial state
    z0_free: Float[Array, "..."]
    # optional latent-space transform
    transform: Optional[ModelTransform] = eqx.field(static=True)

    def __init__(self,
                 integration: DictConfig,
                 prediction: DictConfig,
                 key_z0: jax.Array,
                 model_input: SeriesData,
                 init_strategy: DictConfig,
                 z0_constraint: str,
                 t_scale: float,
                 N_model: float,
                 target_scaler: DataScaler,
                 autonomous: bool = False,
                 transform_cfg: Optional[DictConfig] = None,
                 key_pred: Optional[jax.Array] = None,
                 ):
        super().__init__(
            integration=integration,
            prediction=prediction,
            t_scale=t_scale,
            N_model=N_model,
            target_scaler=target_scaler,
            z0_constraint=z0_constraint,
            autonomous=autonomous,
            key_pred=key_pred,
        )

        resolved = None
        if transform_cfg is not None:
            resolved = OmegaConf.to_container(transform_cfg, resolve=True)
        self.transform = None if resolved is None else hydra.utils.instantiate(transform_cfg)

        builder: Callable = hydra.utils.instantiate(init_strategy)
        self.z0_free = jnp.asarray(
            builder(model_input, key=key_z0, N_model=float(N_model)), dtype=jnp.float32)

    @property
    def z0(self) -> Float[Array, "D"]:
        """
        Enforces constraints on y0 e.g. mass conservation.
        Encodes into transformed latent space if a transform is configured.
        """
        z0_phys = self.constraints_fn(self.z0_free, self.N, self.target_scaler)
        z0_phys = jnp.asarray(z0_phys, dtype=jnp.float32)
        if self.transform is None:
            return z0_phys
        return self.transform.encode(z0_phys)

    @abstractmethod
    def vector_field(self,
                     t: Any,
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        raise NotImplementedError

    def solve(self,
              *,
              model_input: SeriesData,
              args: Optional[Any] = None,
              ) -> dfx.Solution:
        """Returns a diffrax Solution object."""
        ts = model_input.ts
        if args is None:
            args = self.default_args

        if ts.ndim == 2 and ts.shape[1] == 1:
            ts = jnp.squeeze(ts, axis=1)

        sol = dfx.diffeqsolve(
            terms=dfx.ODETerm(self.vector_field),
            solver=self.solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=self.dt0,
            y0=self.z0,
            args=args,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=self.step_control,
            adjoint=dfx.DirectAdjoint(),
            max_steps=int(self.max_steps),
        )
        return sol

    def prediction(self,
                   ts: Float[Array, "T"],
                   zs: Float[Array, "T D"],
                   args: Optional[Any] = None,
                   ) -> Float[Array, "T"]:
        """
        Optional latent transform then calls the predictor."""
        if self.transform is None:
            zs_phys = zs
        else:
            zs_phys = jax.vmap(self.transform.decode)(zs)
        preds = self.predictor(ts, zs_phys, self, args)
        if isinstance(preds, tuple):
            return preds   # UQ: preserve (mean, log_var) — don't collapse to array
        return preds
