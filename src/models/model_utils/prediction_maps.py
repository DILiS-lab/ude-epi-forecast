"""
This is a collection of prediction maps to be used with nodes and ncdes

Note : model generally has type Any, if we specify eqx.Module then we get warnings in pylint
for prediction maps requiring a prior we specify the model type as BaseUDE
"""
from __future__ import annotations
from abc import abstractmethod
from typing import Any, Optional
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import hydra
import equinox as eqx
from omegaconf import DictConfig
from src.models.base_ode import BaseODE

### abstract base class
class PredictionMap(eqx.Module):
    """
    Defines a base contract for all prediction maps

    ts : time series shape (T,)
    zs : latent states ( T, D)
    returns predictions
    """
    @abstractmethod
    def __call__(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
        model: Any,
        args: Optional[Any] = None,
    )-> Float[Array, "T"]:
        raise NotImplementedError


    def plot_label(self, model: Any)-> str:
        """
        Each prediction map should include a label for plotting
        """
        del model
        return self.__class__.__name__



class PredictStateIndex(PredictionMap):
    """
    Generic predictor object for using latent states for prediction
    e.g. idx = 1 , SIR predict : I = Infected
    e.g. idx = 1 , SEIR predict : E = Exposed

    #--- in config
    #predictor:
    #_target_: src.models.prediction_map.PredictStateIndex
    #  idx: 1
    """
    idx: int = eqx.field(static=True)

    def __init__(self, idx: int, key: Optional[jax.Array] = None):
        del key
        self.idx = idx

    def __call__(self,
                 ts: Float[Array,"T"],
                 zs: Float[Array,"T D"],
                 model: Any,
                 args: Optional[Any] = None,
                 ) -> Float[Array,"T"]:
        del ts, model, args
        return zs[:, self.idx]
    def plot_label(self, model: Any) -> str:
        """
        for putting choice on plot
        """
        del model
        return f"latent state z[{self.idx}]"


class PredictInfectionIncidence(PredictionMap):
    """
    SIR  S -> I transitions
    SEIR S -> E

    #--- in config
    #predictor:
    #_target_: src.models.prediction_map.PredictInfectionIncidence
    """
    def __init__(self, key: Optional[jax.Array] = None):
        del key

    def __call__(self,
                ts: Float[Array,"T"],
                zs: Float[Array,"T D"],
                model: BaseODE,
                args: Optional[Any]=None,
                ) -> Float[Array,"T"]:
        flow_fn = getattr(model, "modulated_flows", None)
        if flow_fn is None:
            flow_fn = model.prior.base_flows
        flows = jax.vmap(
            lambda t, z: jnp.stack(flow_fn(t, z, args)))(ts, zs)

        # for SIR, SEIR - 0
        incidence = flows[: , 0]
        return incidence

    def plot_label(self, model: BaseODE) -> str:
        """
        prior aware flow name
        """
        names = model.prior.state_names
        return f"{names[0]}→{names[1]} flow"






class PredictLatentDerivativeSum(PredictionMap):
    """
    S --T_(SE)--> E --T_(EI)--> I --T_(IR)--> R


    # trained flows
    incidence_tr   = incidence   * nn_SE
    progression_tr = progression * nn_EI
    recovery_tr    = recovery    * nn_IR

    # SEIR equations
    dS = - incidence_tr
    dE =   incidence_tr    - progression_tr
    dI =   progression_tr  - recovery_tr
    dR =   recovery_tr

    incidence SEIR ; start=2 , end=4
    """
    # which derivs to add up
    # chosen 2 - sum(dI, dR)
    start: int = eqx.field(static=True, default=2)
    end:   int = eqx.field(static=True, default=4)

    def __init__(self, start: int = 2, end: int = 4, key: Optional[jax.Array] = None):
        del key
        self.start = start
        self.end   = end

    def __call__(self,
                 ts: Float[Array,"T"],
                 zs: Float[Array,"T D"],
                 model: BaseODE,
                 args: Optional[Any]= None,
                 ) -> Float[Array,"T"]:

        # state dim
        latent_dim = zs.shape[1]

        # safeguards
        if not (0 <= self.start < self.end <= latent_dim):
            raise ValueError(
        f"Invalid derivative [{self.start}:{self.end}] \
            for latent_dim={latent_dim}")

        batched_vf = eqx.filter_vmap(
            model.vector_field,
            in_axes=(0, 0, None),
            out_axes=0,)
        dz = batched_vf(ts, zs, args)
        chosen_derivs = dz[:, self.start:self.end]
        deriv_sum = chosen_derivs.sum(axis=1)
        return deriv_sum

    def plot_label(self, model: BaseODE,) -> str:
        """
        plotting label
        """
        del model
        return f"sum(dz[{self.start}:{self.end}])"



class PredictionReadout(PredictionMap):
    """
    learned map from latent
    """
    readout: eqx.Module
    positivity: bool = eqx.field(static=True, default=True)

    def __init__(self, readout_cfg: DictConfig, positivity: bool = True, key: Optional[jax.Array] = None):
        self.positivity = positivity
        self.readout = hydra.utils.instantiate(readout_cfg, key=key)

    def __call__(self,
                 ts: Float[Array,"T"],
                 zs: Float[Array,"T D"],
                 model: Any,
                 args: Optional[Any] = None,
                 ) -> Float[Array,"T"]:

        del ts, args, model
        preds = jax.vmap(self.readout)(zs)

        if self.positivity:
            preds = jax.nn.softplus(preds)

        preds = jnp.squeeze(preds, axis=-1)   # (T,)
        return preds

    def plot_label(self, model: Any) -> str:
        """
        plot label
        """
        del model
        return "readout"


class PredictionPriorBaseFlow(PredictionMap):
    """
    For studying covid with mechanical models the new_cases is
    propoiritional to the first flow

    SIR flow0 S -> I
    SEIR flow1 E-> I
    SEIAR flow1 E-I
    """
    flow_index: int = eqx.field(static=True)

    def __init__(self, flow_index: int, key: Optional[jax.Array] = None):
        del key
        self.flow_index = flow_index

    def __call__(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
        model: Any,
        args: Optional[Any] = None,
    )-> Float[Array, "T"]:

        flows = jax.vmap(
            lambda t, z: jnp.stack(model.prior.base_flows(t, z, args))
        )(ts, zs)
        chosen_flow = flows[:, self.flow_index]
        return chosen_flow * model.t_scale

    def plot_label(self, model: Any) -> str:
        del model
        return f"base_flow {self.flow_index}"




class HeteroscedasticReadout(PredictionMap):
    """
    Heteroscedastic: fully learned mean and log_var from the latent state.
    No physics in the head — the MLP readout over zs predicts both.
        channel 0 → mean   (softplus applied for positivity)
        channel 1 → log_var (unconstrained)
    Returns (mean, log_var) — compatible with nll_loss in loss_functions.py.
    """
    readout: eqx.Module
    positivity: bool = eqx.field(static=True, default=True)

    def __init__(self, readout_cfg: DictConfig, positivity: bool = True, key: Optional[jax.Array] = None):
        self.positivity = positivity
        self.readout = hydra.utils.instantiate(readout_cfg, key=key)

    def __call__(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
        model: Any,
        args: Optional[Any] = None,
    ) -> tuple[Float[Array, "T"], Float[Array, "T"]]:
        del ts, args, model
        out = jax.vmap(self.readout)(zs)   # (T, 2)
        mean_raw = out[:, 0]
        log_var  = out[:, 1]
        mean = jax.nn.softplus(mean_raw) if self.positivity else mean_raw
        return mean, log_var

    def plot_label(self, model: Any) -> str:
        del model
        return "heteroscedastic readout (mean ± σ)"


class HeteroscedasticFlowPrediction(PredictionMap):
    """
    Heteroscedastic: physics mean (prior base flow), MLP-predicted log_var.
    log_var conditioned on scalar flow magnitude only — simple but limited:
    two timesteps with the same flow magnitude look identical regardless of
    compartment state. Prefer HeteroscedasticFlowStatePrediction.
    """
    flow_index:  int = eqx.field(static=True)
    log_var_net: eqx.Module

    def __init__(self, flow_index: int, key: Optional[jax.Array] = None):
        self.flow_index = flow_index
        self.log_var_net = eqx.nn.MLP(
            in_size=1, out_size=1,
            width_size=16, depth=1,
            key=key,
        )

    def __call__(
        self,
        ts:    Float[Array, "T"],
        zs:    Float[Array, "T D"],
        model: Any,
        args:  Optional[Any] = None,
    ) -> tuple[Float[Array, "T"], Float[Array, "T"]]:
        flows = jax.vmap(
            lambda t, z: jnp.stack(model.prior.base_flows(t, z, args))
        )(ts, zs)
        mean    = flows[:, self.flow_index] * model.t_scale
        log_var = jax.vmap(lambda m: self.log_var_net(m[None]).squeeze())(mean)
        return mean, log_var

    def plot_label(self, model: Any) -> str:
        del model
        return f"base_flow {self.flow_index} (heteroscedastic)"


class HeteroscedasticFlowStatePrediction(PredictionMap):
    """
    Heteroscedastic: physics mean (prior base flow), MLP-predicted log_var
    conditioned on the full latent state z = (S, E, I, R, ...).




    Strictly more expressive than HeteroscedasticFlowPrediction: two timesteps
    with the same flow magnitude but different compartment states (e.g. same
    incidence during rise vs fall) receive different uncertainty estimates.

    mean    = prior.base_flows[flow_index](t, z) * t_scale   — physics
    log_var = MLP(z)                                          — state-conditioned
    """
    flow_index:  int = eqx.field(static=True)
    log_var_net: eqx.Module

    def __init__(
        self,
        flow_index: int,
        latent_dim: int,
        key: Optional[jax.Array],
        width_size: int = 16,
        depth: int = 1,
    ):
        self.flow_index = flow_index
        self.log_var_net = eqx.nn.MLP(
            in_size=latent_dim, out_size=1,
            width_size=width_size, depth=depth,
            key=key,
        )

    def __call__(
        self,
        ts:    Float[Array, "T"],
        zs:    Float[Array, "T D"],
        model: Any,
        args:  Optional[Any] = None,
    ) -> tuple[Float[Array, "T"], Float[Array, "T"]]:
        flows = jax.vmap(
            lambda t, z: jnp.stack(model.prior.base_flows(t, z, args))
        )(ts, zs)
        mean    = flows[:, self.flow_index] * model.t_scale
        log_var = jax.vmap(lambda z: self.log_var_net(z).squeeze())(zs)
        return mean, log_var

    def plot_label(self, model: Any) -> str:
        del model
        return f"base_flow {self.flow_index} (heteroscedastic, full latent)"
