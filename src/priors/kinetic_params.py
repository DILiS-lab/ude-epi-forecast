"""
We have the following  methods for initialising kinetic parameters in compartment models
    1. user chosen fixed constant from config
    2. random drawn from a specificed probability distribution
Fixed initialisation can be trainable or not; random initialisation is trainable only:
(fixed,  trainable), (fixed,  non-trainable)
(random, trainable)



A kinetic parameter is  callable as `__call__ -> scalar`.
Trainable scalar bounded to (lower, upper) via a sigmoid transform.



Fixed:
    kinetic_para:
        _target_: src.priors.kinetic_params.KineticParameter
        value: 0.34
        lower: 0.05
        upper: 2.0
        trainable: false

Trainable, starting at `value`:
    kinetic_para:
        _target_: src.priors.kinetic_params.KineticParameter
        value: 1.4
        lower: 0.05
        upper: 2.0
        trainable: true
"""
from __future__ import annotations
from typing import Optional, Mapping
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.models.model_utils.probability_distributions import ProbabilityDistribution, probability_distribution_factory


class KineticParameter(eqx.Module):
    """
    A single scalar kinetic parameter, fixed or trainable within bounds.

    Trainable, starting from a random draw from `start_dist` (e.g. for an ensemble of
    runs with different seeds). start_dist must lie strictly inside (lower, upper);
    with random_init: false it is stored but `value` is the start:
        kinetic_para:
            _target_: src.priors.kinetic_params.KineticParameter
            value: 0.25
            lower: 0.02
            upper: 5.0
            trainable: true
            random_init: true
            start_dist:
                dist_type: log_uniform    # | uniform
                min_value: 0.17
                max_value: 0.45
    """
    # this is for trainable values for the kinetic parameters
    raw: Optional[Float[Array, ""]]

    # the value of a parameter that is not trainable (user value or random draw); None when
    # trainable, whose start lives in raw. Static fields must not differ between the starts of
    # a multistart: a per-start value here would give every start its own compiled program.
    fixed_value: Optional[float] = eqx.field(static=True)

    # probability distribution for random initialisation of
    # kinetic parameters
    start_dist: ProbabilityDistribution | None = eqx.field(static=True)
    # whether the start was drawn from start_dist (start_dist is stored either way)
    random_init: bool = eqx.field(static=True)


    # if trainable - supply boundaries for trained values
    trainable: bool = eqx.field(static=True)
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)


    def __init__(self,
                 *,
                key: jax.Array,
                lower: float,
                upper: float,
                value: Optional[float] = None,
                trainable: bool = False,
                random_init: bool = False,
                start_dist: Mapping | None = None,
                 ):
        """
        Build the parameter from its config block (Hydra passes the yaml keys as arguments).

        CASES

        kinetic para choices=(initalisation, trainable)

        1) (random_init, trainable)
        2) (deterministic, trainable),
        3) (deterministic, non-trainable),
        (random_init, non-trainable) raises: a fixed value that differs per start
        is a static field, so every start would recompile



        if deterministic - must have value
        if random_init   - must have start_dist {dist_type, min_value, max_value, ...}

        NOTE:always need (lower, upper)
            either for training bounds or UDE para correcting bounds


        Returns:
            None - sets trainable, lower, upper, start_dist, random_init, raw (the start, for
            a trainable parameter; None otherwise) and fixed_value (the start, for a parameter
            that is not trainable; None otherwise)

        Args:
            key         - JAX random key, from prior's seed; used
                           when random_init: true
            value       - initial value when random_init : false; - not trainable
            lower       - lower bound; trainable always stays above
            upper       - upper bound; trainable always stays below
            trainable   - whether the optimiser updates the parameter
            random_init - start from start_dist instead of value; stored, so the run
                          printout can say how the start was set; needs trainable
            start_dist  - config block {dist_type, min_value, max_value}, or None;
                          must lie strictly inside (lower, upper)
        """

        if not random_init and value is None:
            raise ValueError("deterministic init needs value")

        if random_init and not trainable:
            raise ValueError("random_init=True needs trainable=True")

        if trainable and lower >= upper:
            raise ValueError(
                f"trainable=True needs lower < upper, got lower={lower}, upper={upper}"
            )
        # a trainable fixed start must sit strictly inside the bounds: on or outside them,
        # logit((value - lower) / (upper - lower)) below is inf or NaN
        if trainable and not random_init and not lower < value < upper:
            raise ValueError(
                f"trainable=True needs lower < value < upper, got lower={lower}, "
                f"value={value}, upper={upper}"
            )

        # if trainable - supply boundaries for trained values
        self.trainable = bool(trainable)
        self.lower = float(lower)
        self.upper = float(upper)

        # start_dist is the probability distribution for random initialisation
        # of kinetic parameters
        if start_dist is None:  # no dist specified in config
            # this is for NOT a probabilistic initialisation
            self.start_dist = start_dist
        # if initial value for the kinetic parameter is drawn from a p-dist

        else:
            # start_dist arg comes from config / none
            self.start_dist = probability_distribution_factory(start_dist)

            # must have well ordering of trainable-bounds and random bounds for the dist
            if not (self.lower < self.start_dist.min_value
                    and self.start_dist.max_value < self.upper):
                # well ordering
                raise ValueError(
                    f"start_dist [{self.start_dist.min_value}, {self.start_dist.max_value}] "
                    f"must be within ({self.lower}, {self.upper})"
                )

        # draw a first value for a kinetic parameter from a p-dist
        self.random_init = bool(random_init)
        if random_init:
            if self.start_dist is None:
                # config checking
                raise ValueError("random_init=True needs a start_dist")
            start = float(self.start_dist.sample(key=key))
        else:
            start = float(value)
        self.fixed_value = start  # user input initialisation, or the random draw

        if not trainable:  # fixed at initialised value
            self.raw = None
            return

        # raw is for the optimiser - any real number
        # u is a fraction from in (0,1)
        u = (self.fixed_value - self.lower) / (self.upper - self.lower)
        # logit is inverse sigmoid
        # raw is setup so that the value property will return u exactly, jax array
        self.raw = jax.scipy.special.logit(jnp.asarray(u, dtype=jnp.float32))
        # the start now lives in raw; keep the static part free of per-start values
        self.fixed_value = None




    @property
    def value(self) -> Float[Array, ""]:
        """
        Processing on the trainable value to keep it within the bounds
        value  maps the returned raw value within the specificed bounds

        Returns:
            value - scalar; fixed_value if not trainable,
                    lower + (upper - lower) * sigmoid(raw) if trainable
        """
        if not self.trainable: #
            return jnp.asarray(self.fixed_value, dtype=jnp.float32)
        return self.lower + (self.upper - self.lower) * jax.nn.sigmoid(self.raw)

    def __call__(self) -> Float[Array, ""]:
        """
        The current value, so a prior can call the parameter, e.g. self.beta().
        """
        return jnp.asarray(self.value, dtype=jnp.float32)
