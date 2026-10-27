"""
Initial conditions for the compartment models, one per compartment, in data units (people)

IntegrationInitialCondition: the user gives the start; fixed, random or trainable
MassConservation: the start is N - sum(rest), e.g. S0 = N - E0 - I0 - R0

assemble_z0 puts them in the order of prior.state_names
"""
from __future__ import annotations
from typing import Optional, Mapping
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.models.model_utils.probability_distributions import ProbabilityDistribution, probability_distribution_factory


class MassConservation(eqx.Module):
    """
    The initial condition determined from the rest by conservation of mass
    """
    def __call__(self, N: float, others: Float[Array, "k"]) -> Float[Array, ""]:
        """
        Returns:
            value - N - sum(others)

        Args:
            N      - population (people)
            others - the other initial conditions (people)
        """
        return N - jnp.sum(others)


class IntegrationInitialCondition(eqx.Module):
    """
    A single initial condition for a compartment, fixed or trainable within bounds.

        E:
            _target_: src.models.model_utils.initial_integration_condition.IntegrationInitialCondition
            value: 50
            lower: 1
            upper: 1e5
            trainable: true
    """
    # trainable value, None if not trainable
    raw: Optional[Float[Array, ""]]

    # the start: user value or the random draw
    fixed_value: float = eqx.field(static=True)

    # probability distribution for random initialisation
    start_dist: ProbabilityDistribution | None = eqx.field(static=True)
    random_init: bool = eqx.field(static=True)

    # if trainable - boundaries for trained values, None if not trainable
    trainable: bool = eqx.field(static=True)
    lower: Optional[float] = eqx.field(static=True)
    upper: Optional[float] = eqx.field(static=True)

    def __init__(self,
                 *,
                 key: jax.Array,
                 value: float,
                 lower: Optional[float] = None,
                 upper: Optional[float] = None,
                 trainable: bool = False,
                 random_init: bool = False,
                 start_dist: Mapping | None = None,
                 ):
        """
        Build the initial condition from its config block

        Args:
            key         - JAX random key, used when random_init: true
            value       - the start when random_init: false
            lower       - lower bound, needed if trainable
            upper       - upper bound, needed if trainable
            trainable   - whether the optimiser updates it
            random_init - start from a draw from start_dist instead of value
            start_dist  - {dist_type, min_value, max_value} or None
        """
        self.trainable = bool(trainable)
        self.random_init = bool(random_init)

        if start_dist is None:
            self.start_dist = None
        else:
            self.start_dist = probability_distribution_factory(start_dist)

        self._check_config(value, lower, upper)

        if self.trainable:
            self.lower, self.upper = float(lower), float(upper)
        else:
            self.lower = self.upper = None

        if self.random_init:
            self.fixed_value = float(self.start_dist.sample(key=key))
        else:
            self.fixed_value = float(value)

        if self.trainable:
            # raw so that value gives back the start; logit is inverse sigmoid
            u = (self.fixed_value - self.lower) / (self.upper - self.lower)
            self.raw = jax.scipy.special.logit(jnp.asarray(u, dtype=jnp.float32))
        else:
            self.raw = None

    def _check_config(self, value: float, lower: Optional[float], upper: Optional[float]) -> None:
        """
        Raises ValueError for configs we can't use
        (log_uniform min_value > 0 is checked in LogUniform)
        """
        dist = self.start_dist

        # a compartment can't be negative
        if not self.random_init and value < 0:
            raise ValueError(f"value must be >= 0, got {value}")
        if dist is not None and dist.min_value < 0:
            raise ValueError(f"start_dist min_value must be >= 0, got {dist.min_value}")

        if self.trainable:
            # bounds missing
            if lower is None or upper is None:
                raise ValueError(f"trainable needs lower and upper, got lower={lower}, upper={upper}")

            # upper , lower wrong order
            if lower >= upper:
                raise ValueError(f"trainable needs lower < upper, got lower={lower}, upper={upper}")

            # on or outside boundaries the logit is inf or NaN
            if not self.random_init and not lower < value < upper:
                raise ValueError(
                    f"trainable needs lower < value < upper, got lower={lower}, value={value}, upper={upper}")

            # start_dist range must lie strictly inside the bounds (lower, upper)
            if dist is not None and not lower < dist.min_value < dist.max_value < upper:
                raise ValueError(
                    f"start_dist [{dist.min_value}, {dist.max_value}] must be within ({lower}, {upper})")

        # missing p-dist
        if self.random_init and self.start_dist is None:
            raise ValueError("random_init needs a start_dist")



    @property
    def value(self) -> Float[Array, ""]:
        """
        Returns:
            value - fixed_value if not trainable,
                    lower + (upper - lower) * sigmoid(raw) if trainable
        """
        if not self.trainable:
            return jnp.asarray(self.fixed_value, dtype=jnp.float32)
        return self.lower + (self.upper - self.lower) * jax.nn.sigmoid(self.raw)

    def __call__(self) -> Float[Array, ""]:
        """
        Returns:
            value - the current value (people)
        """
        return self.value
