"""
Prediction maps for UDE and NODE models.
These map the latent state trajectory z(t) to an observable (e.g. incidence).

Deterministic
    PredictState          — latent state by index
    PredictShedding       — shedding rate applied to latent states
    PredictDerivSum       — sum of dz/dt components
    PredictReadout        — fully learned MLP readout from latent state
    PredictPriorFlow      — prior base flow by index
    PredictFlow           — modulated flow by index (UDE flow-level only)
    PredictKernel         — another map's per-day output weighted over past days
                            (reporting delay, shedding profile, 7-day sum)

Heteroscedastic  (return (mean, log_var); use with nll loss)
    HeteroscedasticReadout    — fully learned mean + log_var from latent state
    HeteroscedasticPriorFlow  — prior base flow mean, state-conditioned log_var
    HeteroscedasticFlow       — modulated flow mean, state-conditioned log_var (UDE flow-level only)

Choosing a prediction map by interaction_level
----------------------------------------------
interaction_level=process:
    The NN multiplies or adds directly to individual flows (e.g. β*S*I/N * m_θ).
    Use PredictFlow / HeteroscedasticFlow — these call model.modulated_processes which
    applies the NN correction.  PredictPriorFlow here drops the correction entirely.

interaction_level=deriv:
    The NN corrects assembled dz/dt components (e.g. dE/dt + m_θ(t,z)).
    Individual flows are never touched by the NN, so PredictPriorFlow is valid:
    it evaluates prior.base_flows at NN-improved states z(t), meaning the
    correction enters indirectly through a better trajectory.  PredictFlow
    does not exist at this level (no modulated_processes method).

pure_prior (alpha=0):
    NN is inactive; PredictPriorFlow is exact.

Note: model typed as Any to avoid pylint warnings.
"""
from __future__ import annotations
from typing import Any, Optional, Sequence
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import hydra
import equinox as eqx
from omegaconf import DictConfig
from src.models.base_ode import BaseODE

### Base class
class PredictionMap(eqx.Module):
    """
    Defines a base contract for all prediction maps

    ts : time series shape (T,)
    zs : latent states ( T, D)
    """
    def __call__(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
        model: Any,
        args: Optional[Any] = None,
    )-> Float[Array, "T"]:
        raise NotImplementedError


    def plot_label(self, _model: Any) -> str:
        """
        Each map must include a label for automated plot
        """
        return self.__class__.__name__



class PredictState(PredictionMap):
    """
    Uses latent states for prediction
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
    def plot_label(self, _model: Any) -> str:
        return f"latent state z[{self.idx}]"



class PredictKernel(PredictionMap):
    """
    Another map's output weighted over the current and past grid days:

        out[g] = weights[0] * base[g] + weights[1] * base[g-1] + ... + weights[K-1] * base[g-K+1]

    The model is saved on a daily grid (SeriesData.grid_ts), so base[g-1] is the day before,
    also when that day has no observation (e.g. Monday's WW sample uses Saturday and Sunday).
    Rate in, rate out; level in, level out: the kernel doesn't change what the base returns.

    weights are per grid day and fixed (not trained); build_model refuses a grid_step other
    than 1. Days before the grid start are filled with the first day's value; dropping those
    observations instead (burn-in through the split masks) comes with the observation windows.

    Examples:
        weights = [0.2, 0.5, 0.3]  reporting delay: 20 % same day, 50 % next day, 30 % day after
        weights = [0, 0, 1]        a 2-day delay
        weights = [1] * 7          7-day sum of a per-day rate
    """
    base: PredictionMap
    weights: tuple[float, ...] = eqx.field(static=True)

    def __init__(self,
                 base: PredictionMap,
                 weights: Sequence[float],
                 key: Optional[jax.Array] = None):
        del key
        self.base = base                                   # built by hydra (nested config)
        self.weights = tuple(float(w) for w in weights)    # hydra passes a ListConfig

    def __call__(self, ts, zs, model, args=None) -> Float[Array, "T"]:
        daily = self.base(ts, zs, model, args)                          # (G,), one per grid day
        n_past = len(self.weights) - 1
        padded = jnp.concatenate([jnp.full(n_past, daily[0]), daily])  # history before the grid
        # 'valid' convolution: out[g] = sum_k weights[k] * daily[g - k]
        return jnp.convolve(padded, jnp.asarray(self.weights), mode="valid")

    def plot_label(self, model: Any) -> str:
        return f"kernel {list(self.weights)} * {self.base.plot_label(model)}"



class PredictShedding(PredictionMap):
    """
    Wastewater observation: the shedding compartments (e.g. E and I) times one
    learnable shedding rate, y = rho * sum(z[idx]).
    rho is positive and trained in log space, so a step changes it by the same
    percentage whatever its size; it also converts people to the data units
    (e.g. gc/L).
    """
    idx: tuple[int, ...] = eqx.field(static=True)
    log_rho: Float[Array, ""]

    def __init__(self,
                 idx: Sequence[int],
                 rho_init: float = 1.0,
                 key: Optional[jax.Array] = None):
        del key
        self.idx = tuple(int(i) for i in idx) # hydra passes a ListConfig
        self.log_rho = jnp.log(jnp.asarray(rho_init, dtype=jnp.float32))

    @property
    def rho(self) -> Float[Array, ""]:
        return jnp.exp(self.log_rho)

    def __call__(self, ts, zs, model, args=None) -> Float[Array, "T"]:
        del ts, model, args
        # sums shedding compartments and multiplies by shedding rate
        return self.rho * jnp.sum(zs[:,jnp.array(self.idx)], axis=-1)

    def plot_label(self, _model: Any) -> str:
        return f"shedding rate * sum(z[{list(self.idx)}])"



class PredictDerivSum(PredictionMap):
    """
    incidence e.g. SEIR; start=2 , end=4
    """
    start: int = eqx.field(static=True)
    end:   int = eqx.field(static=True)

    def __init__(self, start: int, end: int, key: Optional[jax.Array] = None):
        del key
        self.start = start
        self.end   = end

    def __call__(self,
                 ts: Float[Array,"T"],
                 zs: Float[Array,"T D"],
                 model: BaseODE,
                 args: Optional[Any]= None,
                 ) -> Float[Array,"T"]:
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
        # vector_field is dz/dtau = t_scale * dz/dt (the solver's scaled time), so divide
        # by t_scale to get the rate per day, the same units as daily observations
        deriv_sum = chosen_derivs.sum(axis=1) / model.t_scale
        return deriv_sum

    def plot_label(self, _model: BaseODE) -> str:
        return f"sum(dz[{self.start}:{self.end}])"



class PredictReadout(PredictionMap):
    """
    learned map from latent
    """
    readout: eqx.Module
    positivity: bool = eqx.field(static=True, default=True)

    def __init__(self, readout_cfg: DictConfig, key: jax.Array, positivity: bool = True):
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

    def plot_label(self, _model: Any) -> str:
        return "readout"


class PredictPriorFlow(PredictionMap):
    """
    Prior base flow by index (e.g. S→I incidence in SEIR).

    At interaction_level=process: reads the unmodulated process — NN correction is absent.
        Use PredictFlow if you want the NN-corrected flow.
    At interaction_level=deriv: reads the prior flow at NN-corrected states z(t).
        The NN never touches individual flows, so this is the correct prediction map.
    Pure prior (alpha=0): exact by definition.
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
        # flows are already per day (kinetic parameters are per day; t_scale only
        # multiplies the vector field the solver integrates), so no t_scale here
        return flows[:, self.flow_index]

    def plot_label(self, _model: Any) -> str:
        return f"base_flow {self.flow_index}"


class PredictFlow(PredictionMap):
    """
    Modulated flow prediction for UDE models.
    Calls model.modulated_processes — raises AttributeError if the model does not expose it.
    Use PredictPriorFlow for pure-prior or non-UDE models.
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
    ) -> Float[Array, "T"]:
        if not hasattr(model, "modulated_processes"):
            raise AttributeError(
                f"{type(model).__name__} has no modulated_processes")
        flows = jax.vmap(
            lambda t, z: jnp.stack(model.modulated_processes(t, z, args))
        )(ts, zs)
        return flows[:, self.flow_index]   # per day, see PredictPriorFlow

    def plot_label(self, _model: Any) -> str:
        return f"modulated_flow {self.flow_index}"




class HeteroscedasticReadout(PredictionMap):
    """
    Heteroscedastic: fully learned mean and log_var from the latent state.
    Requires :  nll_loss in src/training/loss_functions.py.
    two channel output
        channel 0 → mean   (softplus applied for positivity)
        channel 1 → log_var (unconstrained)
    """
    readout: eqx.Module
    positivity: bool = eqx.field(static=True, default=True)

    def __init__(self, readout_cfg: DictConfig, key: jax.Array, positivity: bool = True):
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

    def plot_label(self, _model: Any) -> str:
        return "heteroscedastic readout (mean ± var)"


class HeteroscedasticPriorFlow(PredictionMap):
    """
    Heteroscedastic: prior base flow mean, state-conditioned log_var.
    # NOTE: division by N

    Same interaction_level semantics as PredictPriorFlow — see that class.
    Two timesteps with identical flow magnitude but different compartment compositions
    (e.g. same incidence during rise vs fall) receive different uncertainty estimates.

    mean    = prior.base_flows[flow_index](t, z)   — from ODE prior, per day
    log_var = MLP(z)                                         — learned, state-conditioned
    """
    flow_index:  int = eqx.field(static=True)
    log_var_net: eqx.Module

    def __init__(self,
                flow_index: int,
                latent_dim: int,
                key: jax.Array,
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
        mean    = flows[:, self.flow_index]   # per day, see PredictPriorFlow
        log_var = jax.vmap(lambda z: self.log_var_net(z / model.N).squeeze())(zs)
        return mean, log_var

    def plot_label(self, _model: Any) -> str:
        return f"base_flow {self.flow_index} (heteroscedastic, full latent)"


class HeteroscedasticFlow(PredictionMap):
    """
    Heteroscedastic UDE prediction: modulated flow mean, state-conditioned log_var.

    mean    = modulated_processes[flow_index](t, z)   — UDE physics + NN, per day
    log_var = MLP(z)                                         — state-conditioned
    """
    flow_index:  int = eqx.field(static=True)
    log_var_net: eqx.Module

    def __init__(self,
                flow_index: int,
                latent_dim: int,
                key: jax.Array,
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
        if not hasattr(model, "modulated_processes"):
            raise AttributeError(
                f"{type(model).__name__} has no modulated_processes")
        flow_fn = model.modulated_processes
        flows = jax.vmap(
            lambda t, z: jnp.stack(flow_fn(t, z, args))
        )(ts, zs)
        mean    = flows[:, self.flow_index]   # per day, see PredictPriorFlow
        log_var = jax.vmap(lambda z: self.log_var_net(z / model.N).squeeze())(zs)
        return mean, log_var

    def plot_label(self, _model: Any) -> str:
        return f"modulated_flow {self.flow_index} heteroscedastic"
