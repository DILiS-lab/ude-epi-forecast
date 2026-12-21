"""
Observation (noise) models: the distribution p(y_t | mu_t) that links the model's prediction
mu_t to the observed data y_t. Trained with the `obs_nll` loss (src/training/loss_functions.py).

The model's prediction map stays a point prediction; it is the MEAN (expected value) of every
observation model below, so "prediction" means the same thing in every noise model and the
ensemble mean of issue #40 averages like with like.

    family               p(y | mu)                              variance                  units of the NLL
    gaussian             N(mu, sigma^2)                         sigma^2                   scaled (model) units
    gaussian_hetero      N(mu, sigma(mu)^2), sigma = MLP(mu)    sigma(mu)^2               scaled (model) units
    negative_binomial    NB2(mean mu, dispersion phi)           mu + mu^2 / phi           counts
    log_normal           log y ~ N(log mu - s^2/2, s^2)         (exp(s^2) - 1) mu^2       scaled (model) units
    poisson              Poisson(mu)                            mu                        counts

Positive parameters (sigma, phi, s) are stored raw and passed through softplus at point of use.
The negative binomial and Poisson are only defined on counts: their NLL maps mu and y back
through the target scaler first, so they work with both raw (y_scaler: identity) and max-scaled data.

Only scalers without an offset (identity, max) are supported: converting a standard deviation
between scaled and raw units is then a single multiplication.

What each method is for:

    used in training (JAX, differentiated):
        nll(mean, obs, scaler)        negative log-likelihood per time point; the obs_nll loss
                                      averages it.
        init_from_residuals(mean, obs, scaler)
                                      only with training.warmup: at the end of the mean-only
                                      warm-up, set the noise parameters from the residuals of
                                      that fit, so the obs_nll phase starts with a matching
                                      noise level (src/training/train_orchestrator.py)

    used after training, per run (src/utils/post_run_analysis.py, src/utils/run_logging.py):
        std(mean, scaler)             predictive standard deviation, raw units; saved as
                                      preds_std_raw and drawn as the error band
        scalar_params()               sigma / phi / s, logged as model/noise_<name>

    used after training, for evaluation (numpy / scipy, never differentiated; raw units):
        quantile(mean, scaler, q)     the q-quantile of p(y | mean) at each time point. Interval
                                      ends for the weighted interval score (WIS) and coverage,
                                      e.g. q = 0.05 and 0.95 for the 90 % interval. Exact, and
                                      asymmetric where the distribution is (log-normal, negative
                                      binomial), unlike mean +- k * std.
        sample(rng, mean, scaler, n)  n draws of p(y | mean) at each time point. For combining
                                      several seed runs into one ensemble distribution (issue #40):
                                      pool every run's draws, then read off the quantiles.

    Nothing in src/ calls quantile() or sample() yet; the evaluation step (WIS + coverage per run,
    then the seed ensemble) is built on them.
"""
from __future__ import annotations
from abc import abstractmethod
from typing import ClassVar, Optional
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from src.data.data_scalings import DataScaler, IdentityScaler, MaxScaler

EPS = 1e-8           # floor for means and observations inside logs
SIGMA_FLOOR = 1e-6   # floor added to every learned scale, keeps the NLL finite
RESIDUAL_FLOOR = 1e-4  # smallest sigma / s set from residuals (a perfect fit would give 0);
                       # for sigma, a fraction of data_scale
PHI_MIN, PHI_MAX = 1e-2, 1e6   # range of phi set from residuals (PHI_MAX: ~Poisson)


def inverse_softplus(x: float) -> float:
    """
    Returns:
        raw - the value whose softplus is x (x > 0)
    """
    x = float(x)
    if x <= 0:
        raise ValueError(f"inverse_softplus needs x > 0, got {x}")
    return float(x + np.log(-np.expm1(-x)))


def linear_scale(scaler: DataScaler) -> float:
    """
    Returns:
        scale - raw units per scaled unit (1 for identity, max_val for max scaling)

    Raises:
        ValueError - the scaler has an offset (min-max, standard, log), so a standard deviation
                     cannot be converted by a single multiplication
    """
    if not isinstance(scaler, (IdentityScaler, MaxScaler)):
        raise ValueError(f"observation models need an identity or max scaler, "
                         f"got {type(scaler).__name__}")
    return float(scaler.inverse_transform(1.0))


def _raw_mean(mean: Float[Array, "T"], scaler: DataScaler) -> np.ndarray:
    """
    Returns:
        mu - the prediction in raw units as float64 numpy, floored at EPS, shape (T,)
    """
    return np.maximum(np.asarray(scaler.inverse_transform(mean), dtype=np.float64), EPS)


class ObservationModel(eqx.Module):
    """
    Base class: p(y | mu) with mu the model's (scaled) prediction.
    """
    # name saved with the run (noise_family)
    family: ClassVar[str] = ""
    # True: only defined on counts (data.modelling_space.observation_space: counts)
    requires_counts: ClassVar[bool] = False

    @abstractmethod
    def nll(self,
            mean: Float[Array, "T"],
            obs: Float[Array, "T"],
            scaler: DataScaler,
            ) -> Float[Array, "T"]:
        """
        Returns:
            nll - negative log-likelihood of each observation, shape (T,)

        Args:
            mean   - model prediction (mean of the distribution), scaled units
            obs    - observations, scaled units
            scaler - the target scaler (scaled <-> raw)
        """

    @abstractmethod
    def init_from_residuals(self,
                            mean: Float[Array, "T"],
                            obs: Float[Array, "T"],
                            scaler: DataScaler,
                            ) -> "ObservationModel":
        """
        The noise parameters that fit the residuals of a given mean prediction best (maximum
        likelihood, or moments where that has no closed form). Used at the end of a mean-only
        warm-up (training.warmup), so the NLL phase starts with a noise level that matches the fit.

        Returns:
            noise - a copy of this observation model with the new parameters

        Args:
            mean   - the model's prediction on the training data, scaled units
            obs    - the training observations, scaled units
            scaler - the target scaler (scaled <-> raw)
        """

    @abstractmethod
    def std(self,
            mean: Float[Array, "T"],
            scaler: DataScaler,
            ) -> Float[Array, "T"]:
        """
        Returns:
            std - predictive standard deviation in RAW (observation) units, shape (T,)

        Args:
            mean   - model prediction, scaled units
            scaler - the target scaler
        """

    @abstractmethod
    def sample(self,
               rng: np.random.Generator,
               mean: Float[Array, "T"],
               scaler: DataScaler,
               n: int,
               ) -> np.ndarray:
        """
        Draws from p(y | mean) at each time point, in RAW (observation) units.

        Returns:
            samples - shape (n, T)

        Args:
            rng    - numpy random generator
            mean   - model prediction, scaled units
            scaler - the target scaler
            n      - number of draws per time point
        """

    @abstractmethod
    def quantile(self,
                 mean: Float[Array, "T"],
                 scaler: DataScaler,
                 q: float,
                 ) -> np.ndarray:
        """
        The q-quantile of p(y | mean) at each time point, in RAW (observation) units.

        Returns:
            quantile - shape (T,)

        Args:
            mean   - model prediction, scaled units
            scaler - the target scaler
            q      - probability level in (0, 1), e.g. 0.05 and 0.95 for a 90 % interval
        """

    def scalar_params(self) -> dict[str, Float[Array, ""]]:
        """
        Returns:
            params - the model's scalar noise parameters after softplus, for per-epoch logging
                     ({} when the noise is not a scalar, e.g. a variance network)
        """
        return {}


class GaussianNoise(ObservationModel):
    """
    Homoscedastic Gaussian: y ~ N(mu, sigma^2), one learned sigma in scaled units.
    """
    family: ClassVar[str] = "gaussian"
    sigma_raw: Float[Array, ""]          # sigma / data_scale, before softplus
    data_scale: float = eqx.field(static=True)

    def __init__(self,
                 sigma_init: float,
                 data_scale: float = 1.0,
                 key: Optional[jax.Array] = None):
        """
        Args:
            sigma_init - starting sigma as a fraction of data_scale, e.g. 0.1 = 10 % of the
                         training maximum, whatever the y scaling
            data_scale - size of the training data in model units (build_observation_model passes
                         the training maximum: ~1 with max scaling, the largest count without)
            key        - unused, accepted so every observation model is built the same way
        """
        del key
        self.data_scale = float(data_scale)
        self.sigma_raw = jnp.asarray(inverse_softplus(sigma_init), dtype=jnp.float32)

    def sigma(self) -> Float[Array, ""]:
        """Returns: sigma in scaled (model) units."""
        return self.data_scale * (jax.nn.softplus(self.sigma_raw) + SIGMA_FLOOR)

    def nll(self, mean, obs, scaler):
        sigma = self.sigma()
        return 0.5 * jnp.log(2 * jnp.pi) + jnp.log(sigma) + 0.5 * ((obs - mean) / sigma) ** 2

    def std(self, mean, scaler):
        return jnp.full_like(mean, self.sigma() * linear_scale(scaler))

    def scalar_params(self):
        return {"sigma": self.sigma()}

    def init_from_residuals(self, mean, obs, scaler):
        # maximum likelihood: sigma = root mean square residual (model units). sigma_raw stores
        # sigma / data_scale, so divide before inverting the softplus
        sigma = float(jnp.sqrt(jnp.mean((obs - mean) ** 2))) / self.data_scale
        return eqx.tree_at(lambda n: n.sigma_raw, self,
                           jnp.asarray(inverse_softplus(max(sigma, RESIDUAL_FLOOR)),
                                       dtype=jnp.float32))

    def sample(self, rng, mean, scaler, n):
        mu = np.asarray(scaler.inverse_transform(mean), dtype=np.float64)
        return rng.normal(mu, np.asarray(self.std(mean, scaler)), size=(n, mu.size))

    def quantile(self, mean, scaler, q):
        from scipy import stats  # lazy: ~0.5 s import, only needed here
        mu = np.asarray(scaler.inverse_transform(mean), dtype=np.float64)
        return stats.norm.ppf(q, mu, np.asarray(self.std(mean, scaler)))


class HeteroscedasticGaussianNoise(ObservationModel):
    """
    Heteroscedastic Gaussian: y ~ N(mu, sigma(mu)^2), sigma = softplus(MLP(mu)).
    The network sees the predicted mean only, so it learns a mean-variance relation. Input and
    output are divided by data_scale, so the network works on numbers of order 1 whatever the
    y scaling (no tanh saturation on raw counts).
    """
    family: ClassVar[str] = "gaussian_hetero"
    net: eqx.nn.MLP
    data_scale: float = eqx.field(static=True)

    def __init__(self,
                 sigma_init: float,
                 width_size: int,
                 depth: int,
                 key: jax.Array,
                 data_scale: float = 1.0):
        """
        Args:
            sigma_init - starting sigma as a fraction of data_scale: the final bias is set to give
                         it, and the final weights are made small, so sigma(mu) starts ~constant
            width_size - hidden width of the variance network
            depth      - number of hidden layers
            key        - JAX random key for the network weights
            data_scale - size of the training data in model units (see GaussianNoise)
        """
        self.data_scale = float(data_scale)
        net = eqx.nn.MLP(in_size="scalar", out_size="scalar",
                         width_size=width_size, depth=depth,
                         activation=jax.nn.tanh, key=key)
        last = net.layers[-1]
        net = eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net,
                          (last.weight * 1e-2,
                           jnp.full_like(last.bias, inverse_softplus(sigma_init))))
        self.net = net

    def sigma(self, mean: Float[Array, "T"]) -> Float[Array, "T"]:
        """Returns: sigma(mu) in scaled (model) units, shape (T,)."""
        rel = jax.nn.softplus(jax.vmap(self.net)(mean / self.data_scale)) + SIGMA_FLOOR
        return self.data_scale * rel

    def nll(self, mean, obs, scaler):
        sigma = self.sigma(mean)
        return 0.5 * jnp.log(2 * jnp.pi) + jnp.log(sigma) + 0.5 * ((obs - mean) / sigma) ** 2

    def std(self, mean, scaler):
        return self.sigma(mean) * linear_scale(scaler)

    def init_from_residuals(self, mean, obs, scaler):
        # the network's output is ~ its final bias (the final weights start small and get no
        # gradient during a mean-only warm-up): set the bias to the root mean square residual,
        # so sigma(mu) starts ~constant at the homoscedastic maximum likelihood value. The
        # network outputs sigma / data_scale, so divide before inverting the softplus
        sigma = float(jnp.sqrt(jnp.mean((obs - mean) ** 2))) / self.data_scale
        bias = self.net.layers[-1].bias
        return eqx.tree_at(lambda n: n.net.layers[-1].bias, self,
                           jnp.full_like(bias, inverse_softplus(max(sigma, RESIDUAL_FLOOR))))

    def sample(self, rng, mean, scaler, n):
        mu = np.asarray(scaler.inverse_transform(mean), dtype=np.float64)
        return rng.normal(mu, np.asarray(self.std(mean, scaler)), size=(n, mu.size))

    def quantile(self, mean, scaler, q):
        from scipy import stats  # lazy: ~0.5 s import, only needed here
        mu = np.asarray(scaler.inverse_transform(mean), dtype=np.float64)
        return stats.norm.ppf(q, mu, np.asarray(self.std(mean, scaler)))


class NegativeBinomialNoise(ObservationModel):
    """
    Negative binomial (NB2) on counts: mean mu, variance mu + mu^2 / phi, one learned phi.
    Small phi = strong overdispersion; phi -> infinity is Poisson.
    """
    family: ClassVar[str] = "negative_binomial"
    requires_counts: ClassVar[bool] = True
    phi_raw: Float[Array, ""]

    def __init__(self, phi_init: float, data_scale: float = 1.0, key: Optional[jax.Array] = None):
        """
        Args:
            phi_init - starting dispersion phi (> 0); e.g. 10 gives a coefficient of variation
                       of about 0.3 at high counts
            data_scale - unused (phi has no units)
            key        - unused
        """
        del data_scale, key
        self.phi_raw = jnp.asarray(inverse_softplus(phi_init), dtype=jnp.float32)

    def phi(self) -> Float[Array, ""]:
        """Returns: dispersion phi."""
        return jax.nn.softplus(self.phi_raw) + SIGMA_FLOOR

    def nll(self, mean, obs, scaler):
        mu = jnp.maximum(scaler.inverse_transform(mean), EPS)   # counts
        y = scaler.inverse_transform(obs)                       # counts
        phi = self.phi()
        # log binomial coefficient Gamma(y+phi) / (Gamma(phi) Gamma(y+1)), written with betaln:
        # the plain gammaln difference loses ~1e-3 to float32 cancellation at thousands of cases
        log_p = (-jnp.log(y + phi) - jax.scipy.special.betaln(y + 1.0, phi)
                 - phi * jnp.log1p(mu / phi)      # phi * log(phi / (phi + mu))
                 - y * jnp.log1p(phi / mu))       # y * log(mu / (phi + mu)), no cancellation
        return -log_p

    def std(self, mean, scaler):
        mu = jnp.maximum(scaler.inverse_transform(mean), EPS)
        return jnp.sqrt(mu + mu ** 2 / self.phi())

    def scalar_params(self):
        return {"phi": self.phi()}

    def init_from_residuals(self, mean, obs, scaler):
        # moments on counts: sum (y - mu)^2 = sum mu + sum mu^2 / phi, solved for phi.
        # Residuals no larger than Poisson (denominator <= 0) give the largest phi allowed
        mu = jnp.maximum(scaler.inverse_transform(mean), EPS)
        y = scaler.inverse_transform(obs)
        excess = float(jnp.sum((y - mu) ** 2 - mu))
        phi = float(jnp.sum(mu ** 2)) / excess if excess > 0 else PHI_MAX
        phi = min(max(phi, PHI_MIN), PHI_MAX)
        return eqx.tree_at(lambda n: n.phi_raw, self,
                           jnp.asarray(inverse_softplus(phi), dtype=jnp.float32))

    def sample(self, rng, mean, scaler, n):
        # gamma-Poisson mixture: rate ~ Gamma(shape phi, mean mu), y ~ Poisson(rate)
        mu, phi = _raw_mean(mean, scaler), float(self.phi())
        rate = rng.gamma(shape=phi, scale=mu / phi, size=(n, mu.size))
        return rng.poisson(rate).astype(np.float64)

    def quantile(self, mean, scaler, q):
        from scipy import stats  # lazy: ~0.5 s import, only needed here
        # scipy: n = phi, p = phi / (phi + mu)
        mu, phi = _raw_mean(mean, scaler), float(self.phi())
        return stats.nbinom.ppf(q, phi, phi / (phi + mu))


class LogNormalNoise(ObservationModel):
    """
    Log-normal with mean mu: log y ~ N(log mu - s^2/2, s^2), one learned s.
    Multiplicative noise (coefficient of variation sqrt(exp(s^2) - 1), the same at every level).
    Max scaling only shifts log y, so s means the same on raw and scaled data.
    """
    family: ClassVar[str] = "log_normal"
    s_raw: Float[Array, ""]

    def __init__(self, s_init: float, data_scale: float = 1.0, key: Optional[jax.Array] = None):
        """
        Args:
            s_init - starting standard deviation of log y (0.3 is about +-30 %)
            data_scale - unused (s has no units)
            key        - unused
        """
        del data_scale, key
        self.s_raw = jnp.asarray(inverse_softplus(s_init), dtype=jnp.float32)

    def s(self) -> Float[Array, ""]:
        """Returns: standard deviation of log y."""
        return jax.nn.softplus(self.s_raw) + SIGMA_FLOOR

    def nll(self, mean, obs, scaler):
        s = self.s()
        log_y = jnp.log(jnp.maximum(obs, EPS))
        loc = jnp.log(jnp.maximum(mean, EPS)) - 0.5 * s ** 2
        return log_y + 0.5 * jnp.log(2 * jnp.pi) + jnp.log(s) + 0.5 * ((log_y - loc) / s) ** 2

    def std(self, mean, scaler):
        mu = jnp.maximum(scaler.inverse_transform(mean), EPS)
        return mu * jnp.sqrt(jnp.expm1(self.s() ** 2))

    def scalar_params(self):
        return {"s": self.s()}

    def init_from_residuals(self, mean, obs, scaler):
        # maximum likelihood with loc = log mu - s^2/2: with r = log y - log mu, minimising
        # log s + mean((r + s^2/2)^2) / (2 s^2) over s gives  s^4/4 + s^2 = mean(r^2),
        # i.e. s^2 = 2 (sqrt(1 + mean(r^2)) - 1)
        r = jnp.log(jnp.maximum(obs, EPS)) - jnp.log(jnp.maximum(mean, EPS))
        m2 = float(jnp.mean(r ** 2))
        s = float(np.sqrt(2.0 * (np.sqrt(1.0 + m2) - 1.0)))
        return eqx.tree_at(lambda n: n.s_raw, self,
                           jnp.asarray(inverse_softplus(max(s, RESIDUAL_FLOOR)), dtype=jnp.float32))

    def sample(self, rng, mean, scaler, n):
        mu, s = _raw_mean(mean, scaler), float(self.s())
        return rng.lognormal(np.log(mu) - 0.5 * s ** 2, s, size=(n, mu.size))

    def quantile(self, mean, scaler, q):
        from scipy import stats  # lazy: ~0.5 s import, only needed here
        mu, s = _raw_mean(mean, scaler), float(self.s())
        return np.exp(np.log(mu) - 0.5 * s ** 2 + s * stats.norm.ppf(q))


class PoissonNoise(ObservationModel):
    """
    Poisson on counts: mean mu, variance mu, no learned parameter (the negative binomial's
    phi -> infinity limit). Like the negative binomial, its NLL maps mu and y back through the
    target scaler first, so it works with both raw and max-scaled data.
    """
    family: ClassVar[str] = "poisson"
    requires_counts: ClassVar[bool] = True

    def __init__(self, data_scale: float = 1.0, key: Optional[jax.Array] = None):
        """
        Args:
            data_scale - unused (no parameter)
            key        - unused, accepted so every observation model is built the same way
        """
        del data_scale, key

    def nll(self, mean, obs, scaler):
        mu = jnp.maximum(scaler.inverse_transform(mean), EPS)   # counts
        y = scaler.inverse_transform(obs)                       # counts
        return mu - y * jnp.log(mu) + jax.scipy.special.gammaln(y + 1.0)

    def std(self, mean, scaler):
        return jnp.sqrt(jnp.maximum(scaler.inverse_transform(mean), EPS))

    def init_from_residuals(self, mean, obs, scaler):
        # no parameter to set: the variance is the mean
        del mean, obs, scaler
        return self

    def sample(self, rng, mean, scaler, n):
        mu = _raw_mean(mean, scaler)
        return rng.poisson(mu, size=(n, mu.size)).astype(np.float64)

    def quantile(self, mean, scaler, q):
        from scipy import stats  # lazy: ~0.5 s import, only needed here
        return stats.poisson.ppf(q, _raw_mean(mean, scaler))
