"""
Neural stochastic differential equations

z(t) = z0 + \int f(t,z) dt + \int g(t,z) dW_t








Requires BaseODE & BaseDiffEq class

-  z0, initial condition ( + constraint + transform)
-  integration ( stepsize, dt0, )
- solve
- vector field
- prediction
_ __call__





"""
# pylint: disable=trailing-whitespace
# pylint: disable=invalid-name
# pylint: disable=unused-argument
from typing import Any, Optional
from collections.abc import Mapping, Callable
from omegaconf import DictConfig
import hydra
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PyTree, PRNGKeyArray
import equinox as eqx
import diffrax as dfx
from diffrax import ControlTerm, MultiTerm, ODETerm,  VirtualBrownianTree
# local imports
from src.data.model_input import SeriesData
from src.data.data_scalings import DataScaler
from src.models.base_ode import BaseDiffEq

# TODO: finish ns-ude
#from src.priors.base_mechanical_prior import CompartmentModelBase

from src.models.model_utils.nn_utils import make_nn_input, scale_final_layer_weights



NNFn = Callable[[Float[Array, "..."]], Float[Array, "..."]]


class NeuralStochasticDiffEq(BaseDiffEq):
    """
    Neural stochastic differential equation
    """
    nn_raw: tuple[eqx.Module, ...]

    encoder: NNFn   # xi_{\theta_{2}} (  x0 ) = \xi _{\theta_{2} ( t0 , y0 )}
    # Maps initial control value x0 into latent initial state z0.

    f_drift: NNFn
    # Autonomous drift: R^{H+1} -> R^H.
    # Active on both training and forecast windows.

    def __init__(self,
                 nn_cfg: DictConfig,
                 forecast_cfg: DictConfig,
                 encoder_cfg: DictConfig,
                 integration: DictConfig,
                 prediction: DictConfig,
                 model_input: SeriesData,
                 init_strategy: DictConfig,
                 z0_constraint: str,
                 key: PRNGKeyArray,
                 t_scale: float,
                 N_model: float,
                 target_scaler: DataScaler,
                 autonomous: bool = False,
                 ):

        # RNG
        key_fnn, key_drift, key_pred, key_diffusion, key_z0 = jax.random.split(key, 6)
        self.key_diffusion = key_diffusion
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

        #--------------------------------------------#
        # Initialise NNs
        #--------------------------------------------#
        self.f_theta = hydra.utils.instantiate(nn_cfg, key=key_fnn)
        self.f_drift = hydra.utils.instantiate(forecast_cfg, key=key_drift)






        #--------------------------------------------#
        # Initial condition for ode integration
        #--------------------------------------------#
        self.z0_free = jax.random.normal(key_z0, shape=(hidden_dim,))



    def initial_state(self,
                      model_input: SeriesData,
                      args: Optional[Any] = None,
                      ) -> Float[Array, "H"]:
        """
        Return latent initial state z0.
        Matches the ODE/UDE interface.
        """
        del model_input, args
        return self.z0


    def vector_field(self,
                     t: Float[Array, ""],
                     z: Float[Array, "H"],
                     args: Optional[PyTree] = None,
                     ) -> Float[Array, " H C "]:
        """
        Builds the NSDE vector field f(z(s))
        """
        nn_in = make_nn_input(t, z, self.autonomous)
        nn_out = self.f_theta(nn_in)
        dz = self.t_scale* (self.drift.rhs()  + self.diffusion.rhs() )

        return dz





    def solve(self,
              model_input: SeriesData,
              args: Optional[PyTree] = None,
              ) -> dfx.Solution:
        """
        Solves:
        dz/dt = f_drift(t, z)dt   +  g_theta(t, z) dW_t
        """
        ts = model_input.ts
        if args is None:
            args = self.default_args

        if ts.ndim == 2 and ts.shape[1] == 1:
            ts = jnp.squeeze(ts, axis=1)


        z0 = self.initial_state(model_input=model_input, args=args)

        brownian_motion = VirtualBrownianTree(ts[0], ts[-1],
                                              tol=1e-3,
                                              shape=(),
                                              key=self.key_diffusion
                                              )
        drift = self.drift.rhs
        diffusion = self.diffusion.rhs
        terms = MultiTerm(ODETerm(drift), ControlTerm(diffusion, brownian_motion))

        sol = dfx.diffeqsolve(
            terms=terms,
            solver=self.solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=self.dt0,
            y0=z0,
            args=args,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=self.step_control,
            adjoint=dfx.DirectAdjoint(),
            max_steps=int(self.max_steps),
        )
        return sol
