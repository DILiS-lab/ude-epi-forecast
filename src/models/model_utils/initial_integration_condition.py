"""
Initial conditions for the compartment models, one per compartment, in data units (people)

IntegrationInitialCondition: the start is given in the z0 config block; fixed, random or trainable
MassConservation: the start is N - sum(rest), e.g. S0 = N - E0 - I0 - R0

assemble_z0 puts them in the order of prior.state_names

Examples of correct usage
-------------------------
z0 config block in the prior yaml, keys = prior.state_names (S, E, I, R not S0, E0 ..)
values in people; the uppers (here 1e5 each) must sum to less than the population N

SEIR: S from mass conservation, E and I trainable, R fixed at 0
    z0:
      S:
        _target_: src.models.model_utils.initial_integration_condition.MassConservation
      E:
        _target_: src.models.model_utils.initial_integration_condition.IntegrationInitialCondition
        value: 50
        lower: 1
        upper: 1e5
        trainable: true
      I:
        _target_: src.models.model_utils.initial_integration_condition.IntegrationInitialCondition
        value: 30
        lower: 1
        upper: 1e5
        trainable: true
      R:
        _target_: src.models.model_utils.initial_integration_condition.IntegrationInitialCondition
        value: 0

SIS: no R; I trainable from a random draw (start_dist inside (lower, upper))
    z0:
      S:
        _target_: src.models.model_utils.initial_integration_condition.MassConservation
      I:
        _target_: src.models.model_utils.initial_integration_condition.IntegrationInitialCondition
        value: 30
        lower: 1
        upper: 1e5
        trainable: true
        random_init: true
        start_dist: {dist_type: log_uniform, min_value: 10, max_value: 1000}

in python (BaseODE does this; N = 1000 people, identity scaler so scale = 1)
    z0 = {"S": MassConservation(),
          "I": IntegrationInitialCondition(value=30, lower=1, upper=500, trainable=True, key=key)}
    check_z0_config(z0, ("S", "I"), N=1000)            # once, at build
    assemble_z0(z0, ("S", "I"), N=1000, scale=1.0)     # -> [970., 30.]

Not allowed (each raises ValueError)
    - no MassConservation, or two initial conditions values declared as MassConservation
    - keys that don't match state_names, e.g. S0 or a missing R
    - trainable without lower / upper, or value on / outside (lower, upper)
    - largest possible values of the others summing to >= N
"""
from __future__ import annotations
from typing import Optional, Mapping
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.models.model_utils.probability_distributions import (ProbabilityDistribution,
                                                              probability_distribution_factory)


class MassConservation(eqx.Module):
    """
    This is for an initial value of a compartment which we use mass conservation
        to determine using the other values
    """
    def __init__(self, key: Optional[jax.Array] = None):
        """
        Args:
            key - unused; taken so BaseODE builds every z0 entry the same way
        """
        del key

    def __call__(self, N: float, others: Float[Array, "k"]) -> Float[Array, ""]:
        """
        Returns:
            value - N - sum(others)

        Args:
            N      - population (people)
            others - the other initial condition values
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

    # the value when not trainable: "value" from the z0 config block or the random draw; None
    # when trainable, whose start lives in raw. Static, so it must not differ between the
    # starts of a multistart (a per-start value would give every start its own compiled program)
    fixed_value: Optional[float] = eqx.field(static=True)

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
                 value: Optional[float] = None, # for non random initalisation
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
            value       - Optional the start when random_init: false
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
            # the start now lives in raw; keep the static part free of per-start values
            self.fixed_value = None
        else:
            self.raw = None

    def _check_config(self, value: Optional[float], lower: Optional[float], upper: Optional[float]) -> None:
        """
        Raises ValueError for configs we can't use
        (log_uniform min_value > 0 is checked in LogUniform)
        """
        dist = self.start_dist

        # without random_init the start is value, so it must be given
        # (first: the checks below compare value with numbers)
        if not self.random_init and value is None:
            raise ValueError("random_init: false needs a value")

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





def check_z0_config(z0: dict , state_names: tuple, N:float)-> None:
    """
    Checks that the config is correct, once at build, so the mass-conservation
    compartment can never go negative during training
    - state names unique, and match the z0 keys exactly
    - only one compartment set to arise from the mass conservation symmetry / constraint
    - the others' largest possible values sum to less than N
      (positivity of each value is checked in IntegrationInitialCondition)

    Returns:
        None - raises ValueError at the first failure

    Args:
        z0 - instantiated initial conditions {name: IntegrationInitialCondition | MassConservation},
            must match state names which are declared in the prior python files
        state_names - tuple of state names
        N - population (people)
    """
    # repeated state name - the dict keys can't repeat
    if len(set(state_names)) != len(state_names):
        raise ValueError(f"state_names must be unique, got {state_names}")

    # config keys vs prior compartments e.g. SIR config on a SEIR prior has E missing
    missing = [name for name in state_names if name not in z0]
    extra = [name for name in z0 if name not in state_names]
    if missing or extra:
        raise ValueError(f"z0 keys must equal state_names {state_names}: missing {missing}, extra {extra}")

    # none - nothing makes the sum equal N
    # two or more - N - sum(rest) isn't defined, they'd need each other
    mass = [name for name in state_names if isinstance(z0[name], MassConservation)]
    if len(mass) != 1:
        raise ValueError(f"z0 needs exactly one MassConservation, got {mass}")

    # largest value each one can take during the whole run:
    # trainable - can move up to upper
    # random_init - the draw is at most max_value
    # fixed - just the value
    largest = {}
    for name in state_names:
        ic = z0[name]
        if isinstance(ic, MassConservation):
            continue
        if ic.trainable:
            largest[name] = ic.upper
        elif ic.random_init:
            largest[name] = ic.start_dist.max_value
        else:
            largest[name] = ic.fixed_value

    # worst case for the mass conservation compartment e.g. S0 = N - (sum(rest)), rest all at their largest
    # if that is still > 0 then S0 > 0 always, so no check needed during training
    if sum(largest.values()) >= N:
        raise ValueError(
            f"{mass[0]}0 could go negative: largest possible {largest} sum to "
            f"{sum(largest.values())}, must be < N = {N}")


def assemble_z0(z0: dict, state_names: tuple, N:float, scale: float)-> Float[Array, "D"]:
    """
    The initial state of the solve, in model units and state_names order.
    Called by BaseODE.z0 on every step: the dict is already instantiated and checked
    (check_z0_config) in BaseODE.__init__

    Returns:
        z0 - initial conditions, shape (len(state_names),), model units

    Args:
        z0 - instantiated initial conditions {name: IntegrationInitialCondition | MassConservation}
        state_names - tuple of state names, sets the order
        N - population in model units (N_model)
        scale - people -> model units, e.g. 1 / max_val for the max scaler
    """
    # first pass: every compartment given in the z0 config block,
    # remember which one is mass conservation
    mass_name = None  # stop a pylint warning
    values = {}
    for name in state_names:
        # isinstance is fine inside jit - it looks at the class, not the traced value
        if isinstance(z0[name], MassConservation):
            mass_name = name
        else:
            values[name] = z0[name]() * scale   # people -> model units

    # second pass: the mass conservation one from the rest e.g. S0 = N - (E0 + I0 + R0)
    # N is already in model units, so no scale here
    values[mass_name] = z0[mass_name](N, jnp.stack(list(values.values())))

    # put back in the prior's order: z[i] must match state_names[i] (see derivs / base_flows)
    return jnp.stack([values[name] for name in state_names]).astype(jnp.float32)


def check_z0_mass_conservation(z0: Float[Array, "D"],
                               N: float,
                               interaction_level: str,
                               rtol: float = 1e-5,
                               ) -> None:
    """
    The prior's flows and process / parameter corrections move people between
    compartments, so the total stays N for the whole run, provided it starts at N.
    Only a derivative correction (interaction_level='deriv') can change the total.
    So for every other level the initial state must already sum to N.


    rtol = 1e-5: float32 only resolves S0 to ~1e-7 * N (8 people at N = 8.3e7), so a
    correct z0 is off by far less; 1e-5 * N is 830 people on COVID, 0.01 on N = 1010.

    Returns:
        None - raises ValueError if sum(z0) is not N within rtol

    Args:
        z0                - initial state before any latent transform, model units
        N                 - population, model units
        interaction_level - "process", "parameter" or "deriv" (construction_factory)
        rtol              - relative tolerance on sum(z0) = N
    """
    # derivative correction: the total isn't conserved anyway
    if str(interaction_level).lower() == "deriv":
        return
    total = float(jnp.sum(z0))
    if abs(total - N) > rtol * N:
        raise ValueError(
            f"z0 sums to {total:.6g}, N = {N:.6g} (off by {abs(total - N) / N:.2e} relative, "
            f"tolerance {rtol:g}); with interaction_level='{interaction_level}' the total stays "
            f"at its start, so z0 must sum to N. Use a z0 block with MassConservation, or a "
            f"z0_constraint that conserves N.")
