"""
Module to make NCDE-NODE  model

Training window:
    Build a continuous control path X(t) from observed data.
    Solve a drift + CDE system:
        dz/dt = f_drift(t, z)  +  f_theta(t, z) @ dX/dt

    Both f_drift and f_theta receive gradient signal every training step.

Forecast window:
    Control signal ends; only the drift term runs:
        dz/dt = f_drift(t, z)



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

f_drift = autonomous drift vector field:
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
from src.data.model_input import SeriesData
from src.models.base_ode import BaseDiffEq
from src.models.model_utils.nn_utils import make_nn_input
# from src.models.model_utils.model_transform import ModelTransform
from src.data.model_input import CDEData
from src.data.data_scalings import DataScaler

NNFn = Callable[[Float[Array, "..."]], Float[Array, "..."]]




class NcdeNode(BaseDiffEq):
    """
    NCDE-NODE model.
    following : https://arxiv.org/pdf/2106.11028

    C = control_dim
    H = hidden_dim
    T = number of saved time points

    """
    encoder: NNFn   # xi_{\theta_{2}} (  x0 ) = \xi _{\theta_{2} ( t0 , y0 )}
    # Maps initial control value x0 into latent initial state z0.

    f_theta: NNFn  # f_{theta1}
    # CDE vector field. Output reshaped to (hidden_dim, control_dim).

    f_drift: NNFn
    # Autonomous drift: R^{H+1} -> R^H.
    # Active on both training and forecast windows.

    x0_data: Float[Array, "C"] = eqx.field(static=True)
    # Fixed initial control value model_input.xs[0] = [t0, y0].

    # dimensions
    hidden_dim:  int = eqx.field(static=True)
    control_dim: int = eqx.field(static=True)


    def __init__(self,
                 nn_cfg: DictConfig,
                 forecast_cfg: DictConfig,
                 encoder_cfg: DictConfig,
                 integration: DictConfig,
                 prediction: DictConfig,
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

        # RNG
        key_fnn, key_drift, key_encoder, key_pred, key_x0 = jax.random.split(key, 5)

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
        self.encoder = hydra.utils.instantiate(encoder_cfg, key=key_encoder)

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
        Applies constraints e.g. positivity before encoding.
        """
        return self.constraints_fn(self.x0_data, self.N, self.target_scaler)


    @property
    def z0(self) -> Float[Array, "H"]:
        """
        Latent initial state for the CDE solve.
        Constraint is applied to x0 before encoding.
        """
        z0 = self.encoder(self.x0)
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
        ## removed t_scale
        vf_matrix = self.t_scale * nn_out.reshape(self.hidden_dim, self.control_dim)
        return vf_matrix





    def solve(self,
              model_input: CDEData,
              args: Optional[PyTree] = None,
              ) -> dfx.Solution:
        """
        Solve the NCDE on a window where the control signal is available.

        Solves:
        dz/dt = f_drift(t, z)  +  f_theta(t, z) @ dX/dt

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
            max_steps=int(self.max_steps),
        )
        return sol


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

    def controlled_rhs(self,
                       t: Float[Array, ""],
                       z: Float[Array, "H"],
                       control,
                       args: Optional[PyTree] = None,
                       ) -> Float[Array, "H"]:
        """
        dz/dt = f_drift(t, z)  +  f_theta(t, z) @ dX/dt
        Both terms are active on the training window so both receive gradients.
        """
        drift = self.f_drift(make_nn_input(t, z, self.autonomous))
        cde   = self.vector_field(t, z, args) @ control.derivative(t)
        return drift + cde

    def node_rhs(self,
                 t: Float[Array, ""],
                 z: Float[Array, "H"],
                 args: Optional[PyTree] = None,
                 ) -> Float[Array, "H"]:
        """
        Forecast ODE: drift term only, no control signal.
        f_drift is trained on every training step so it extrapolates directly.
        """
        return self.f_drift(make_nn_input(t, z, self.autonomous))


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
                dz/dt = f_drift(t, z)
        """
        if args is None:
            args = self.default_args

        # Part 1 : solve trained model on training data to get z[t_f]
        train_sol = self.solve(model_input=train_input, args=args)
        # need z[t_f] to be z0 for forecasting for NCDE
        z_final = train_sol.ys[-1]

        # pure neural NCDE: latent state has no compartment structure
        y0_prior = z_final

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
            y0  =  y0_prior, #### NOTE
            args=args,
            saveat=dfx.SaveAt(ts=ts_forecast),
            stepsize_controller=self.step_control,
            adjoint=dfx.DirectAdjoint(),
            max_steps=int(self.max_steps),
        )
        # combine?
        preds_train = self.prediction(train_input.ts,
                                      train_sol.ys,
                                      args)

        preds_fore = self.prediction(ts_forecast,
                                     forecast_sol.ys,
                                     args)

        # concat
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


    def latent_dzdt(self,
                    t: Float[Array, ""],
                    z: Float[Array, "H"],
                    control,
                    args: Optional[Any] = None):
        """
        Full latent derivative on the training window. Used only for diagnostics.
        dz/dt = f_drift(t, z) + f_theta(t, z) @ dX/dt
        """
        return self.controlled_rhs(t, z, control, args)


    # compute_diags / compute_node_diags / training_scalars moved to model_diagnostics.py
    # def compute_diags(self, *, model_input, args=None, zs=None): ...
    # def compute_node_diags(self, *, ts, zs, args=None): ...
    # def training_scalars(self, t, z, args=None): ...


    def project_mass_cons(self, z):
        eps = 1e-10
        z_pos = jnp.maximum(z, eps)
        return self.N * z_pos / jnp.sum(z_pos)

