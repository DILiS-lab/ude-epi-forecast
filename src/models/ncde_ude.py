"""
Module to make NCDE-UDE  model

Training / encoding window:
    Build a continuous control path X(t) from observed data.
    Solve a Neural CDE:
        dz/dt = F_theta(t, z) @ dX/dt

Forecast window:
    Stop using the control signal.
    Continue from the final CDE latent state using a Neural ODE:
        dz/dt = g_theta(t, z)



z(t) = z(t0)  +  int_0^t f_theta1 ( z(s) )   *    dX(s)    ds


where
#  X := g (t, y(t))   ,   g (,)  is   continous control path constructed from data
X(t) : [t0, t1 ] -> mathbb{R}^{C}  , C = control dim
z(0) = xi_theta2 ( t0, x0)

Following ;
https://arxiv.org/pdf/2106.11028
diffrax
torchcde


Neural Controlled Differential Equation

The full pipeline for constructing and solving NCDE :

Alg Steps             Paper         Our Operations
#------------------------------------------------------#
input data (ts, ys)   (t_i , x_i)    [ model_input.tsd]
 → xs                  ( x  )        [ done in model_input]
 → coeffs                            [ done in model_input]
 → control X(t)           X_x        [ make_control ]
 → solve dz = f(z) dX              [ solve ]
 → z(t)                            [ = sol.ys  = output from solve ]    (T,hidden)
 → predictor(z)                    [ predictor method  ]


 ** this is different to node due to probably using a Readout/head nn-layer
we have input data (ts, ys)


DIMS
------------
C = control dimension  ( w in paper )  = )
H = hiddden dimension  ( v in paper )  : choice
T = num observations   ()              = len(ts) {{for covid/full synthetic}}


fF_theta = CDE vector field:
    autonomous:     R^{H}     -> R^{H x C}
    non-autonomous: R^{H+1} -> R^{H x C}

g_theta = forecast NODE vector field:
    autonomous:     R^{H}     -> R^{H}
    non-autonomous: R^{H+1} -> R^{H}

xi_theta = encoder:
    R^{C} -> R^{H}

f(z)  * dX
(H,C) * (C,1) = (H,1)


Initial state pipeline:
---------------------------------

for UDE
z0_free -> [constraints] -> z0

for NCDE
x0_free -> [constraints] -> x0 -> [encoder] -> z0

"""
# pylint: disable=trailing-whitespace
# pylint: disable=unused-argument
from typing import Any, Optional, cast
from collections.abc import Callable
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PyTree, PRNGKeyArray
import hydra
import diffrax as dfx
import equinox as eqx
from omegaconf import DictConfig
# local
from src.data.model_input import CDEData, SeriesData
from src.data.data_scalings import DataScaler
from src.models.base_ode import BaseDiffEq
# from src.models.model_utils.z0_constraints import z0_constraints_factory  # handled by BaseDiffEq
from src.models.model_utils.nn_utils import make_nn_input, scale_final_layer_weights
from src.priors.base_mechanical_prior import CompartmentModelBase


NNFn = Callable[[Float[Array, "..."]], Float[Array, "..."]]


class NcdeUde(BaseDiffEq):
    """
    NCDE-UDE model: physics prior on the forecast, CDE encoder on the training window.
    following : https://arxiv.org/pdf/2106.11028

    C = control_dim
    H = hidden_dim
    T = number of saved time points
    """
    prior: CompartmentModelBase

    encoder: NNFn   # xi_{\theta_{2}} (x0)
    # Maps initial control value x0 into latent initial state z0.

    readout: NNFn
    # Prediction head

    f_theta: NNFn  # f_{theta1}
    # CDE vector field.
    # Output is reshaped to (hidden_dim, control_dim).
    # used on training window

    g_theta: NNFn
    # Forecast NODE vector field
    # Used after the control signal ends (forecast window)

    x0_data: Float[Array, "C"] = eqx.field(static=True)
    # Fixed initial control value model_input.xs[0] = [t0, y0].

    # dimensions
    hidden_dim:  int = eqx.field(static=True)
    control_dim: int = eqx.field(static=True)


    def __init__(self,
                 nn_cfg: DictConfig,
                 forecast_cfg: DictConfig,
                 encoder_cfg: DictConfig,
                 readout_cfg: DictConfig,
                 integration: DictConfig,
                 prediction: DictConfig,
                 prior_cfg: DictConfig,
                 model_input: CDEData,
                 init_strategy: DictConfig,
                 z0_constraint: str,
                 key: PRNGKeyArray,
                 control_dim: int,
                 hidden_dim: int,
                 t_scale: float,
                 N_model: float,
                 target_scaler: DataScaler,
                 autonomous: bool = False,
                 ):

        # RNG — no key_pred here; predictor for NcdeUde typically needs none
        key_fnn, key_gnn, key_encoder, key_readout, key_x0, key_prior = jax.random.split(key, 6)

        super().__init__(
            integration=integration,
            prediction=prediction,
            t_scale=t_scale,
            N_model=N_model,
            target_scaler=target_scaler,
            z0_constraint=z0_constraint,
            autonomous=autonomous,
            key_pred=None,
        )

        #--------------------------------------------#
        # Compartment model prior
        #--------------------------------------------#
        self.prior = hydra.utils.instantiate(prior_cfg,
                                             N=self.N,
                                             t_scale=self.t_scale,
                                             key=key_prior,
                                             )

        #--------------------------------------------#
        # Initialise NNs
        #--------------------------------------------#
        self.f_theta = hydra.utils.instantiate(nn_cfg, key=key_fnn)
        self.g_theta = hydra.utils.instantiate(forecast_cfg, key=key_gnn)
        self.g_theta = scale_final_layer_weights(self.g_theta, 1e-3)

        self.encoder = hydra.utils.instantiate(encoder_cfg, key=key_encoder)
        self.readout = hydra.utils.instantiate(readout_cfg, key=key_readout)

        #--------------------------------------------#
        # NCDE dims
        #--------------------------------------------#
        self.hidden_dim  = int(hidden_dim)     # H
        self.control_dim = int(control_dim)    # C

        #--------------------------------------------#
        # Initial condition for ode integration
        #--------------------------------------------#
        builder: Callable = hydra.utils.instantiate(init_strategy)
        self.x0_data = jnp.asarray(
            builder(model_input, key=key_x0), dtype=jnp.float32)


    def initial_state(self,
                      model_input: CDEData,
                      args: Optional[Any] = None,
                      ) -> Float[Array, "H"]:
        """
        Return latent initial state z0.
        Matches the ODE/UDE interface.
        """
        del model_input, args
        return self.z0


    @property
    def x0(self) -> Float[Array, "C"]:
        """
        Initial data signal x0 = [t0, y0].
        No gradients — not trainable.
        """
        return jax.lax.stop_gradient(self.x0_data)


    @property
    def z0(self) -> Float[Array, "H"]:
        """
        Latent initial state for the CDE solve.
        Applies constraints to the encoder output.
        """
        z0_free = self.encoder(self.x0)
        z0 = self.constraints_fn(z0_free, self.N, self.target_scaler)
        return jnp.asarray(z0, dtype=jnp.float32)


    def vector_field(self,
                     t: Float[Array, ""],
                     z: Float[Array, "H"],
                     args: Optional[PyTree] = None,
                     ) -> Float[Array, " H C "]:
        """
        Builds the CDE vector field f(z(s)) — matrix-valued function.
        Returns a matrix with shape (hidden_dim, control_dim).

        if autonomous:    R^{H}   -> R^{H * C}
        if non-autonomous R^{H+1} -> R^{H * C}
        """
        nn_in = make_nn_input(t, z, self.autonomous)
        nn_out = self.f_theta(nn_in)
        vf_matrix = nn_out.reshape(self.hidden_dim, self.control_dim)
        return vf_matrix


    @eqx.filter_jit
    def __call__(self,
                 *,
                 model_input: SeriesData,
                 args: Optional[Any] = None,
                 ) -> Float[Array, "T"]:
        """
        Solve NCDE and read out predictions.
        """
        sol = self.solve(model_input=model_input, args=args)
        ts = cast(Float[Array, "T"], sol.ts)
        zs = cast(Float[Array, "T D"], sol.ys)
        preds = self.prediction(ts, zs, args)
        return jnp.asarray(preds, dtype=jnp.float32)


    def node_rhs(
            self,
            t: Float[Array, ""],
            z: Float[Array, "H"],
            args: Optional[PyTree] = None,
        ) -> Float[Array, "H"]:
        """
        Forecast ODE: pure compartment model from projected physical state.
        Projects z onto the compartment simplex before computing prior flows
        so the dynamics are always bounded regardless of where the CDE left z.
        """
        z_physical = self.project_to_compartment(z)
        return self.prior.derivs(t, z_physical, args)


    def controlled_rhs(self, t, z, control, args=None):
        """
        Training: compartment model drift on projected state + CDE correction in free z-space.
        Projection keeps prior.derivs bounded; CDE correction acts in unconstrained z.
        """
        drift = self.node_rhs(t, z, args)
        control_term = self.vector_field(t, z, args) @ control.derivative(t)
        return drift + control_term


    def forecast(self,
                 *,
                 train_input,
                 forecast_input,
                 args: Optional[Any] = None,
                 ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """
        Run NCDE-ODE forecasting.

        1) Solve the NCDE on the observed training/control window.

        2) Take the final latent state z_final = z(t_train_end) to be
            the initial state for the forecast window.

        3) Forecast by solving an ODE from z_final on the forecast window:
                dz/dt = g_theta(t, z)
        """
        if args is None:
            args = self.default_args

        # Part 1 : solve trained model on training data to get z[t_f]
        train_sol = self.solve(model_input=train_input, args=args)
        z_final_free = train_sol.ys[-1]
        z_final = self.project_to_compartment(z_final_free)

        # Part 2 : forecast FROM z_final
        ts_forecast = jnp.asarray(forecast_input.ts, dtype=jnp.float32)

        if  ts_forecast.ndim == 2 and ts_forecast.shape[1] == 1:
            ts_forecast = jnp.squeeze(ts_forecast, axis=1)


        forecast_sol = dfx.diffeqsolve(
            terms = dfx.ODETerm(self.node_rhs),
            solver = self.solver,
            t0  = ts_forecast[0],
            t1  = ts_forecast[-1],
            dt0 = self.dt0,
            y0  = z_final,
            args=args,
            saveat=dfx.SaveAt(ts=ts_forecast),
            stepsize_controller=self.step_control,
            adjoint=dfx.DirectAdjoint(),
            max_steps=int(self.max_steps),
        )

        preds_train = self.prediction(train_input.ts,
                                      train_sol.ys,
                                      args)

        preds_fore = self.prediction(ts_forecast,
                                     forecast_sol.ys,
                                     args)

        preds_tot = jnp.concatenate([preds_train, preds_fore])
        zs_tot = jnp.concatenate([train_sol.ys, forecast_sol.ys], axis=0)
        ts_tot = jnp.concatenate([train_sol.ts, forecast_sol.ts], axis=0)

        ### ys is used for compatibility with diffrax zs = sol.ys
        sol_tot = {
            "ts" : ts_tot,
            "ys" : zs_tot,
            "train_sol" : train_sol,
            "forecast_sol" : forecast_sol,
        }
        return preds_tot, sol_tot


    def project_to_compartment(self, z):
        """Project free latent state onto the compartment simplex."""
        eps = 1e-10
        z_pos = jnp.maximum(z, eps)
        return self.N * z_pos / jnp.sum(z_pos)


    def solve(self,
              model_input: CDEData,
              args: Optional[PyTree] = None,
              ) -> dfx.Solution:
        """
        Solve the NCDE on a window where the control signal is available (training).

        dz/dt = node_rhs(t, z) + F_theta(t, z) @ dX/dt

        return diffrax obj
        """
        ts = jnp.asarray(model_input.ts)
        if args is None:
            args = self.default_args

        if ts.ndim == 2 and ts.shape[1] == 1:
            ts = jnp.squeeze(ts, axis=1)

        z0 = self.initial_state(model_input=model_input, args=args)
        control = self.get_control(model_input)
        term = dfx.ODETerm(lambda t, z, args: self.controlled_rhs(t, z, control, args))

        sol = dfx.diffeqsolve(
            terms=term,
            solver=self.solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=self.dt0,
            y0=z0,
            args=args,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=self.step_control,
            adjoint=dfx.DirectAdjoint(),
            max_steps=int(self.max_steps),)
        return sol


    #-----------------------------------------------------------------#
    # Helper, diagnostics and standard boilerplate methods
    #-----------------------------------------------------------------#

    def latent_dzdt(self,
                    t: Float[Array, ""],
                    z: Float[Array, "H"],
                    control,
                    args: Optional[Any] = None):
        """
        Explicitly compute the latent derivative induced by the control.
        Used only for diagnostics:
        dz/dt = F_theta(t, z) @ dX/dt
        """
        vf = self.vector_field(t, z, args)      # (H, C)
        dX_dt = control.derivative(t)           # (C,)
        return vf @ dX_dt                       # (H,)


    def get_coeffs(self, model_input: CDEData) -> Any:
        """ expose coeffs from model_input """
        coeffs = model_input.coeffs
        return coeffs

    def get_control(self, model_input: CDEData) -> Any:
        """ expose control from model_input """
        control = model_input.control
        return control

    def get_channels(self, model_input: CDEData) -> Any:
        """
        model_input has discrete channels

        (t_i , y_i) =  diag in product space
        (t_i , y_i ) -> x_{i}
        """
        disc_channels = model_input.xs
        return disc_channels
