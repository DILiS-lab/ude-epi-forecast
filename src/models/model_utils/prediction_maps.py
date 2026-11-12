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

Noise wrappers  (wrap one of the maps above for the mean, add the noise; return a tuple)
    NegBinNoise           — (mean, log_r):     one dispersion r,  loss neg_binom
    LogNormalNoise        — (mean, log_sigma): one noise scale,   loss lognormal_nll
    HeteroscedasticNoise  — (mean, log_var):   network log_var(z), loss nll

    NegBinNoise and LogNormalNoise are homoscedastic: one number for the whole series.
    HeteroscedasticNoise learns the noise with a network, so it changes per time point.
    None of them copies mean code: they call the wrapped map (e.g. PredictFlow).
    The wrapped map is built by hydra without a key, so it must be key-free
    (everything above except PredictReadout).

HeteroscedasticReadout  (return (mean, log_var); use with nll loss)
    One network gives both mean and log_var from the latent state, so there is no
    separate mean map to wrap; it stays its own class.

Choosing a prediction map by interaction_level
----------------------------------------------
interaction_level=process:
    The NN multiplies or adds directly to individual flows (e.g. β*S*I/N * m_θ).
    Use PredictFlow (or a noise wrapper around it) — it calls model.modulated_processes which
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
import numpy as np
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


class NegBinNoise(PredictionMap):
    """
    Negative binomial noise around any mean map: one trainable dispersion r for the
    whole series. Use with loss neg_binom, counts only (y_scaler: identity).

    mean     = mean_map(ts, zs)        — e.g. PredictFlow (new cases per day)
    variance = mean + mean**2 / r      — grows with the mean; r → ∞ is Poisson

    Homoscedastic in the sense of one noise parameter (r) for every time point, not a
    network; for a network see HeteroscedasticNoise.
    The inner mean_map is built by hydra before this wrapper, without a key, so only
    key-free maps work (PredictFlow, PredictPriorFlow, PredictShedding, PredictState,
    PredictDerivSum).
    """
    mean_map: PredictionMap
    log_r: Float[Array, ""]

    def __init__(self,
                 mean_map: PredictionMap,
                 log_r_init: float = 1.6094,
                 key: Optional[jax.Array] = None):
        """
        Returns:
            None - sets mean_map and log_r

        Args:
            mean_map   - built prediction map that returns the mean, e.g. PredictFlow
            log_r_init - starting log dispersion; log(5) ≈ 1.61 gives r = 5
            key        - unused, BaseODE passes it to every prediction map
        """
        del key
        self.mean_map = mean_map
        self.log_r    = jnp.asarray(log_r_init, dtype=jnp.float32)

    def __call__(
        self,
        ts:    Float[Array, "T"],
        zs:    Float[Array, "T D"],
        model: Any,
        args:  Optional[Any] = None,
    ) -> tuple[Float[Array, "T"], Float[Array, ""]]:
        """
        Returns:
            mean  - output of mean_map, one value per time point
            log_r - the trainable log dispersion (scalar)

        Args:
            ts    - time points
            zs    - latent states at ts
            model - the model, passed through to mean_map
            args  - optional extra inputs, passed through to mean_map
        """
        return self.mean_map(ts, zs, model, args), self.log_r

    def std(self, mean: np.ndarray) -> np.ndarray:
        """
        Returns:
            std - standard deviation of the counts, sqrt(mean + mean**2 / r)

        Args:
            mean - predicted counts (raw units, same as the data)
        """
        r = float(np.exp(np.asarray(self.log_r)))
        return np.sqrt(mean + mean ** 2 / r)

    def plot_label(self, model: Any) -> str:
        return f"{self.mean_map.plot_label(model)} (neg. binomial)"


class LogNormalNoise(PredictionMap):
    """
    Log-normal noise around any mean map: one trainable sigma for the whole series.
    Use with loss lognormal_nll, positive data (e.g. wastewater concentration).

    log(y) ~ Normal(log(mean), sigma**2), so mean is the median of y and the spread
    grows with it (about ±sigma * 100 % for small sigma).

    Homoscedastic in the sense of one noise parameter (sigma) for every time point, not
    a network; for a network see HeteroscedasticNoise.
    Same key-free restriction on mean_map as NegBinNoise.
    """
    mean_map: PredictionMap
    log_sigma: Float[Array, ""]

    def __init__(self,
                 mean_map: PredictionMap,
                 log_sigma_init: float = -0.6931,
                 key: Optional[jax.Array] = None):
        """
        Returns:
            None - sets mean_map and log_sigma

        Args:
            mean_map       - built prediction map that returns the median, e.g. PredictShedding
            log_sigma_init - starting log noise scale; log(0.5) ≈ -0.69 gives sigma = 0.5
            key            - unused, BaseODE passes it to every prediction map
        """
        del key
        self.mean_map  = mean_map
        self.log_sigma = jnp.asarray(log_sigma_init, dtype=jnp.float32)

    def __call__(
        self,
        ts:    Float[Array, "T"],
        zs:    Float[Array, "T D"],
        model: Any,
        args:  Optional[Any] = None,
    ) -> tuple[Float[Array, "T"], Float[Array, ""]]:
        """
        Returns:
            mean      - output of mean_map (the median of y), one value per time point
            log_sigma - the trainable log noise scale (scalar)

        Args:
            ts    - time points
            zs    - latent states at ts
            model - the model, passed through to mean_map
            args  - optional extra inputs, passed through to mean_map
        """
        return self.mean_map(ts, zs, model, args), self.log_sigma

    def std(self, mean: np.ndarray) -> np.ndarray:
        """
        Returns:
            std - standard deviation of y on the data scale,
                  median * sqrt(exp(sigma**2) * (exp(sigma**2) - 1))

        Args:
            mean - predicted median (data units)
        """
        s2 = float(np.exp(2.0 * np.asarray(self.log_sigma)))
        return mean * np.sqrt(np.exp(s2) * (np.exp(s2) - 1.0))

    def plot_label(self, model: Any) -> str:
        return f"{self.mean_map.plot_label(model)} (log-normal)"


class HeteroscedasticNoise(PredictionMap):
    """
    Gaussian noise around any mean map, with a learned variance that changes per time
    point: log_var = MLP(z / N). Use with loss nll.

    mean    = mean_map(ts, zs)   — e.g. PredictFlow (UDE flow level) or PredictPriorFlow
    log_var = MLP(z / N)         — state-conditioned, so the same incidence during rise
                                   and fall can get different uncertainty

    Replaces HeteroscedasticFlow (= PredictFlow + this) and HeteroscedasticPriorFlow
    (= PredictPriorFlow + this). The network takes this wrapper's key; mean_map must be
    key-free (built by hydra before the wrapper).
    """
    mean_map: PredictionMap
    log_var_net: eqx.Module

    def __init__(self,
                 mean_map: PredictionMap,
                 latent_dim: int,
                 key: jax.Array,
                 width_size: int = 16,
                 depth: int = 1,
    ):
        """
        Returns:
            None - sets mean_map and log_var_net

        Args:
            mean_map   - built prediction map that returns the mean, e.g. PredictFlow
            latent_dim - number of latent states D, the network's input size
            key        - JAX random key for log_var_net
            width_size - width of log_var_net
            depth      - depth of log_var_net
        """
        self.mean_map = mean_map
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
        """
        Returns:
            mean    - output of mean_map, one value per time point
            log_var - learned log variance, one value per time point (scaled units)

        Args:
            ts    - time points
            zs    - latent states at ts
            model - the model, passed through to mean_map; model.N scales the net input
            args  - optional extra inputs, passed through to mean_map
        """
        mean    = self.mean_map(ts, zs, model, args)
        log_var = jax.vmap(lambda z: self.log_var_net(z / model.N).squeeze())(zs)
        return mean, log_var

    def plot_label(self, model: Any) -> str:
        return f"{self.mean_map.plot_label(model)} (heteroscedastic)"
