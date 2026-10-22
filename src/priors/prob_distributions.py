"""
Module to store probability distributions for random initialisation of kinetic parameters
Factory intentionally made to reduce clutter in config block


every probability distribution needs:
1) map from the interval:= [min_value, max_value) into the p-dist, inverse Cumulative Distribution Function (CDF)
2) possibily extra post __init__ checks

here u is a random number drawn from Uniform[0,1) , equally likely
So, u is the actual random number
from_unit maps u to a parameter value inside [min_value, max_value), with the p-dist's shape
for multistart: each seed gives a different key, so a different u, so a different start
(LHS will instead choose the u's spread evenly over [0, 1))
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any
import jax
import jax.numpy as jnp
from jaxtyping import Array


class ProbabilityDistribution(ABC):
    """
    base class for a shared contract between all
    probability distributions
    """
    min_value : float
    max_value : float

    def __post_init__(self):
        """
        Check to make sure min_value, max_value entered correctly

        Returns: check
        """
        if not self.min_value < self.max_value:
            raise ValueError(f"must have min_value < max_value, got min_value={self.min_value},max_value={self.max_value}")


    @abstractmethod
    def from_unit(self, u: float | Array) -> float | Array:
        """
        Map u in [0,1) to a value of the distribution
        this is an inverse CDF

        Returns:
        cdf_inv in [min_value, max_value)

        Args:
            u in [0,1)
        """

    def sample(self, key: jax.Array) -> Array:
        """
        One random draw from the distribution.

        Returns:
            scalar, in [min_value, max_value)

        Args:
            key - JAX random key
        """
        # even spread
        # each p-dist class has a from_unit method to convert this
        # start value into a value in the probability dist
        return self.from_unit(jax.random.uniform(key))


@dataclass(frozen=True)
class Uniform(ProbabilityDistribution):
    """
    Uniform distribution
    """
    min_value: float
    max_value: float

    def from_unit(self, u: float | Array) -> float | Array:
        """
        Map u in [0, 1) to a value in [min_value, max_value) (inverse CDF).

        Returns:
            cdf_inv in [min_value, max_value)
            cdf_inv = min_value + (max_value - min_value) * u


        Args:
            u in [0,1)
        """
        cdf_inv = self.min_value + (self.max_value - self.min_value) * u
        return cdf_inv



@dataclass(frozen=True)
class LogUniform(ProbabilityDistribution):
    """
    Log-uniform distribution on [min_value, max_value): uniform in log(value).
    """
    min_value: float
    max_value: float

    def __post_init__(self):
        """
        use base class post_init check
        but also need to make sure min_value >0 , since log
        """
        super().__post_init__() # min_value < max_value

        if self.min_value<= 0:
            raise ValueError(f"Must have min_value > 0 , got low={self.min_value}")


    def from_unit(self, u: float | Array) -> float | Array:
        """
        Map u in [0, 1) to a value in [min_value, max_value) (inverse CDF).


        Returns:
            cdf_inv in [min_value, max_value]
            cdf_inv = min_value *  (max_value /  min_value) ** u

        Args:
            u - float or array in [0,1)
        """
        cdf_inv = self.min_value * (self.max_value/self.min_value) ** u
        return cdf_inv



@dataclass(frozen=True)
class LogNormal(ProbabilityDistribution):
    """
    Log-normal distribution truncated to [min_value, max_value)
    log(value) is normal with mean log(median) and standard deviation log_std, cut to the interval.
    Truncated so that the actual value is within a kinetic parameter's bounds.
    """
    min_value: float
    max_value: float
    median: float       # exp(mean of log(value)); the peak region, e.g. a literature estimate
    log_std: float      # standard deviation of log(value); 0.5 is about a factor 1.6 either side

    def __post_init__(self):
        """
        use base class post_init check
        but also need to make sure min_value >0 , median > 0, since log
        and log_std > 0
        """
        super().__post_init__() # min_value < max_value

        if self.min_value <= 0:
            raise ValueError(f"Must have min_value > 0, got min_value={self.min_value}")
        if self.median <= 0:
            raise ValueError(f"Must have median > 0, got median={self.median}")
        if self.log_std <= 0:
            raise ValueError(f"Must have log_std > 0, got log_std={self.log_std}")


    def from_unit(self, u: float | Array) -> float | Array:
        """
        Map u in [0, 1) to a value in [min_value, max_value) (inverse CDF).

        Returns:
            cdf_inv in interval := [min_value, max_value)
            cdf_inv = exp(mu + log_std * Phi^-1(Phi(a) + (Phi(b) - Phi(a)) * u)),
            mu = log(median),
            Phi = standard normal CDF,
            a = (log(min_value) - mu) / log_std,    ## min
            b = (log(max_value) - mu) / log_std     ## max

        Args:
            u - float or array in [0,1)
        """
        mu = jnp.log(self.median)
        # the interval's ends in standard-normal units, then their CDF values
        cdf_a = jax.scipy.stats.norm.cdf((jnp.log(self.min_value) - mu) / self.log_std)
        cdf_b = jax.scipy.stats.norm.cdf((jnp.log(self.max_value) - mu) / self.log_std)
        # u picks a point between cdf_a and cdf_b; ppf (inverse normal CDF) maps it back
        z = jax.scipy.stats.norm.ppf(cdf_a + (cdf_b - cdf_a) * u)
        cdf_inv = jnp.exp(mu + self.log_std * z)
        return cdf_inv










# dict of declare probability distributions
# note these are instances of the classes not just a string registry
PROB_DIST_REGISTRY: dict[str, type[ProbabilityDistribution]] = {
    "uniform": Uniform,
    "log_uniform": LogUniform,
    "log_normal": LogNormal,
}


# Factory intentionally made to reduce clutter in config block
def probability_distribution_factory(dist_cfg: Mapping[str, Any]) -> ProbabilityDistribution:
    """
    Build a probability distribution from its declared config block.
    We use pop and dict conversion because the config block containts two types of keys
    1) dist_type - class selector
    2) min_value, max_value - arg for class
    This is different from loss_factory , construction_factory
    Returns:
        dist - an instance of the class named by dist_type

    Args:
        dist_cfg - mapping with dist_type ("uniform" | "log_uniform" | "log_normal") and
                   that class's fields, e.g. min_value, max_value (and also median, log_std for log_normal)
    """

    # copy into a plain dict, so pop() below doesn't change the caller's config
    params = dict(dist_cfg)
    # take dist_type out; what is left (min_value, max_value) goes to the class
    dist_type = str(params.pop("dist_type")).lower()

    if dist_type not in PROB_DIST_REGISTRY:
        raise ValueError(
            f"Unknown dist_type '{dist_type}', expected;{list(PROB_DIST_REGISTRY)}"
        )
    # look up the class, then call it with the remaining keys as keyword arguments:
    # LogUniform(**{"min_value": 0.17, "max_value": 0.45})
    #   == LogUniform(min_value=0.17, max_value=0.45)
    # A misspelt key  raises TypeError here.
    return PROB_DIST_REGISTRY[dist_type](**params)
