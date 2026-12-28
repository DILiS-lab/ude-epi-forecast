"""
UDE — config-driven Universal Differential Equation builder for compartment ODEs

A compartment ode/prior has latent compartments e.g. S,E,I,R = z of dim(z) = D
and flows f^{i} : z[i] -> z[j].  e.g. for SEIR, f^{1} := beta * S * I : S=z[0] --> E=z[1]


A compartment ODE have three levels of structure ; flows , derivs (vector field components), parameters
The derivs are assembled from linear combinations of the flows


interaction_level : "process"   — NN modifies individual prior processes (the
                                    prior calls them flows: prior.base_flows);
                                    dz/dt assembled via prior.derivs.
                    "deriv"     — NN modifies the assembled dz/dt vector directly.
                    "parameter" -

interaction_type  : "perturbative"   — obj  *  (1 + alpha * L(nn))
                    "additive"       — L(L_inv(obj) + alpha * nn)
                    "replacement"    — obj  = L(nn)

The config names a construction (e.g. construction: process_perturbative), which
fixes the level, the type and the link L together; only the pairings in
CONSTRUCTIONS (model_utils/ude_consistency.py) can be configured. The network
has no final activation: its output range is set by L, applied in interaction().

Gating (obj * nn) is not offered: with a final bias it is perturbative with that
bias shifted by 1, so it adds nothing to compare (documents/mia_results.tex,
"Equivalence of gating and perturbative interaction").


The initial condition for integration is handled as:

z0_raw   -------->  z0_free_raw    ------->  z0
initialise           trainable               latent state
trainable                                    constraints imposed
entries



Requires BaseODE class which gives
-  z0, initial condition ( constraint )
-  integration ( stepsize, dt0 )
- solve
- vector field
- prediction
_ __call__

"""
# pylint: disable=trailing-whitespace
# pylint: disable=invalid-name
from typing import Any, Callable, Optional
from omegaconf import DictConfig
import hydra
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array
import equinox as eqx
# local imports
from src.data.data_structures import SeriesData
from src.data.data_scalings import DataScaler
from src.models.base_ode import BaseODE
from src.priors.base_compartment_model import CompartmentModelBase
from src.models.model_utils.nn_utils import (make_nn_input, parse_nn_input_mode,
                                             population_for_log, scale_final_layer_weights)
from src.models.model_utils.ude_consistency import LINKS, construction_factory, parameter_links
from src.models.model_utils.ude_consistency import check_kinetic_params_not_corrected_and_trainable
from src.models.model_utils.initial_integration_condition import check_z0_mass_conservation


class UDE(BaseODE):
    """
    UDE with config-driven interaction level and type.
    Inherits prior, nn_raw, active_idx, active_alpha from BaseODE.
    """
    prior: CompartmentModelBase
    nn_raw: tuple[eqx.Module, ...]


    # static: control branches (if/elif)
    # how & where the NN & ODE interact. Only `construction` comes from config;
    # level and type are derived from it.
    construction:      str = eqx.field(static=True)
    interaction_type:  Optional[str] = eqx.field(static=True)
    interaction_level: str = eqx.field(static=True)
    # one (link, link_inv) per corrected index, used in interaction(); link_inv is
    # None where unused. Kinetic parameters each get a link onto their own bounds.
    links: tuple[tuple[Callable, Optional[Callable]], ...] = eqx.field(static=True)

    # what does the NN see
    # (name, option) pairs, e.g. (("t", "raw"), ("I", "normalized")); from the nn_input_mode config
    nn_inputs: tuple[tuple[str, str], ...] = eqx.field(static=True)
    # N in people, for the option log; None if no compartment uses it
    N_people: Optional[float] = eqx.field(static=True)
    # periods in days for t: fourier; None otherwise
    periods: Optional[tuple[float, ...]] = eqx.field(static=True)

    # where does the NN correct
    active_idx:   tuple[int, ...]   = eqx.field(static=True)
    active_alpha: tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self,
        # configs
        nn_cfg: DictConfig,
        prior_cfg: DictConfig,
        prediction: DictConfig,
        integration: DictConfig,
        # for z0: either init_strategy + z0_constraint (old path) or z0_cfg (new path)
        init_strategy: Optional[DictConfig],
        z0_constraint: Optional[str],
        model_input: SeriesData,
        key: jax.Array,
        target_scaler: DataScaler,
        t_scale: float,
        N_model: float,
        # ude parameters
        alpha: tuple,
        construction: str,
        nn_input_mode: DictConfig,
        periods: Optional[tuple] = None,
        autonomous: bool = False,
        # ODE start (build_ode_init): kinetic parameter name -> start value, for the prior;
        # None keeps the yaml values
        kinetic_start: dict[str, float] | None = None,
        # compartment name -> start value (people), e.g. {"E": 21.3}, for the z0 entries (BaseODE);
        # None keeps the yaml values
        z0_start: dict[str, float] | None = None,      # None for the old path
        z0_cfg: Optional[DictConfig] = None,
        # observation model p(y | prediction), built by build_model from cfg.noise; None without one
        noise: Optional[eqx.Module] = None,) -> None:
        """
        Build a UDE: the compartment prior, the base class (solver, z0, predictor), then one
        correction network per active index

        Returns:
            None - sets prior, nn_raw, the fields saying where, how and on what inputs the
                networks act, and the BaseODE fields

        Args:
            nn_cfg        - config block of the correction network (one is built per active index)
            prior_cfg     - config block of the compartment prior
            prediction    - config block of the prediction map P: z -> y
            integration   - config block; solver, stepsize_controller, dt0, max_steps
            init_strategy - config block of the z0 builder (old z0 path)
            z0_constraint - name of the z0 constraint (old z0 path)
            model_input   - data window (scaled)
            key           - JAX random key, split for the networks, the prior, z0 and the predictor
            target_scaler - scaler of the observations
            t_scale       - time scale, the solver runs in tau = t / t_scale
            N_model       - population in model units (scaled by target_scaler)
            alpha         - 0/1 mask of the active corrections, one entry per correctable index
            construction  - name of the UDE construction, e.g. "process_perturbative"
            nn_input_mode - what the networks see, name -> option, e.g. {t: raw, I: log}
            periods       - periods in days, only read for t: fourier
            autonomous    - must be False: a UDE leaves t out of nn_input_mode instead
            kinetic_start - kinetic parameter name -> start value; None keeps the yaml values
            z0_start      - compartment name -> start value (people); None keeps the yaml values
            z0_cfg        - config block of the z0 entries (new z0 path); None for the old path
            noise         - observation model p(y | prediction); None without one
        """
        key_model, key_z0, key_pred = jax.random.split(key, 3)
        key_nn, key_prior = jax.random.split(key_model, 2)

        #--------------------------------------------#
        # Compartment prior
        #--------------------------------------------#
        # built before BaseODE, which needs prior.state_names for the z0 config block
        # each start overrides that parameter's value, e.g. beta={"value": 0.598};
        # instantiate merges these into its own copy, so prior_cfg (the run's config) is unchanged
        start_overrides = {name: {"value": value} for name, value in (kinetic_start or {}).items()}
        prior = hydra.utils.instantiate(prior_cfg,
                                        N=float(N_model),   # scaled
                                        key=key_prior,
                                        **start_overrides,
                                        )

        super().__init__(
            integration=integration,
            prediction=prediction,
            autonomous=autonomous,
            t_scale=t_scale,
            target_scaler=target_scaler,
            N_model=N_model,
            key_z0=key_z0,
            key_pred=key_pred,
            model_input=model_input,
            init_strategy=init_strategy,
            z0_constraint=z0_constraint,
            z0_cfg=z0_cfg,
            z0_start=z0_start,
            state_names=prior.state_names,
            noise=noise,
        )
        self.prior = prior

        self.construction = str(construction).lower()
        self.interaction_level, self.interaction_type = construction_factory(self.construction)
        # either z0 path: unless the NN corrects the derivatives, the run keeps sum(z) = N
        check_z0_mass_conservation(self.z0, self.N, self.interaction_level)


        #--------------------------------------------#
        #  NN coupling
        #--------------------------------------------#
        # the dict decides whether the network sees t, so autonomous would be a second switch
        if autonomous:
            raise ValueError("autonomous: true is not used by a UDE, "
                             "leave t out of nn_input_mode instead")
        self.nn_inputs = parse_nn_input_mode(nn_input_mode, self.prior.state_names)
        # only computed for log, so runs without it keep working with every scaler
        uses_log = any(option == "log" for _, option in self.nn_inputs)
        self.N_people = population_for_log(self.target_scaler, self.N) if uses_log else None
        # config gives a list; a tuple of floats keeps the static field hashable
        self.periods = None if periods is None else tuple(float(p) for p in periods)
        # in config :  alpha = [1.0 , 0.0 , ... ]
        # 1.0 => modulate the object
        # 0.0 => do not correct the object
        # calc active modulation indices, split keys for instantiating nn's
        self.active_alpha, self.active_idx = self._init_active_correct(alpha)
        check_kinetic_params_not_corrected_and_trainable(
            self.prior, self.interaction_level, self.active_idx
        )
        # one (link, link_inv) per corrected index; a kinetic parameter's link is
        # built from its own (lower, upper)
        if self.interaction_level == "parameter":
            self.links = parameter_links(self.construction, self.prior, self.active_idx)
        else:
            self.links = tuple(LINKS[self.construction] for _ in self.active_idx)
        keys = jax.random.split(key_nn, len(self.active_idx))

        # instantiate nns
        self.nn_raw = tuple(hydra.utils.instantiate(nn_cfg, key=k) for k in keys)
        self.nn_raw = tuple(scale_final_layer_weights(nn, 1e-4) for nn in self.nn_raw)




    def _init_active_correct(
                        self,
                        alpha: tuple,
                        ) -> tuple[tuple[float, ...], tuple[int, ...]]:
        """
        construct active indices based on alpha
        """
        alpha = tuple(float(a) for a in alpha)
        active_idx = tuple(i for i, a in enumerate(alpha) if abs(float(a)) > 1e-12)
        active_alpha = tuple(float(alpha[i]) for i in active_idx)
        return active_alpha, active_idx






    def interaction(self, obj, nn: tuple):
        """
        Apply NN interaction to obj at the active indices on compartment models.
        Any interaction_level is corrected the same way, so this is generic
        over obj's meaning:

        interaction_level: (  where )
          "process"    — obj is a list of scalar processes; assembled via prior.rhs
          "deriv"      — obj is a jnp.ndarray of shape (D,)
          "parameter"  — obj is a list of kinetic parameter values at time t
                         assembled via prior.base_flows(kinetic=...)

        interaction_type: (  how )
          "perturbative"   — obj[i]  * (1 + alpha_i * L(nn_i))
          "additive"       — obj[i]  = L(L_inv(obj[i]) + alpha_i * nn_i)
          "replacement"    — obj[i]  = L(nn_i)

        Kinetic parameters use the additive form for both constructions, with a
        link onto the parameter's own (lower, upper). L / L_inv are self.links[k].
        """
        output = jnp.asarray(obj)

        for idx, nn_i, alpha_i, (link, link_inv) in zip(
                self.active_idx, nn, self.active_alpha, self.links):
            u = jnp.squeeze(nn_i)

            if self.interaction_level == "parameter" or self.interaction_type == "additive":
                # f[i] = L(L_inv(f[i]) + alpha_i * u): added where f[i] is unconstrained,
                # then mapped back; L = identity at deriv level, so f[i] + alpha_i * u
                output = output.at[idx].set(link(link_inv(output[idx]) + alpha_i * u))

            elif self.interaction_type == "perturbative":
                # f[i] * (1 + alpha_i * L(u)); L = expm1, so at alpha = 1 this is f[i] * exp(u)
                output = output.at[idx].mul(1.0 + alpha_i * link(u))

            elif self.interaction_type == "replacement":
                # f[i] = L(u); the prior value is discarded, alpha only selects the index
                output = output.at[idx].set(link(u))
            else:
                raise ValueError(f"Unknown interaction type: {self.interaction_type!r}")
        return output





    def _correction_object(
        self,
        t: Float[Array, ""],
        z: Float[Array, "D"],
    ) -> Float[Array, "n_obj"]:
        """
        The full uncorrected object the interaction acts on at (t, z):
        prior processes, kinetic parameter values, or the assembled derivative.

        Full, not just the active entries, because interaction() indexes into
        it with active_idx.
        """
        if self.interaction_level == "parameter":
            names = self.prior.kinetic_parameter_names
            return jnp.stack([getattr(self.prior, n)() for n in names])
        if self.interaction_level == "process":
            return jnp.stack(list(self.prior.base_flows(t, z)))
        return self.prior.derivs(t, z)


    def evaluate_nn_output(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
    ) -> Float[Array, "T n_active"]:
        """
        Network output m_theta(t) at each solved timestep, as passed to
        interaction(). Diagnostic only: this is not the correction the model
        applied -- see evaluate_correction for that. Cols match active_idx order.
        """
        def _at(t: Float[Array, ""], z: Float[Array, "D"]) -> Float[Array, "n_active"]:
            return jnp.stack(self._nn_outputs(t, z))
        return jax.vmap(_at)(ts, zs)


    def evaluate_correction(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
    ) -> Float[Array, "T n_active"]:
        """
        The correction actually applied at each active index: corrected - base.

        Goes through interaction(), so it is the same arithmetic the integrator
        used and cannot drift from it. Together with evaluate_base_values this
        gives

            base + correction == the corrected object

        for every interaction type, replacement included -- so anything
        downstream can reconstruct the corrected object without knowing alpha
        or whether the rule was multiplicative.

        Cols match active_idx order.
        """
        def _at(t: Float[Array, ""], z: Float[Array, "D"]) -> Float[Array, "n_active"]:
            obj = self._correction_object(t, z)
            corrected = self.interaction(obj, self._nn_outputs(t, z))
            return jnp.stack([corrected[i] - obj[i] for i in self.active_idx])
        return jax.vmap(_at)(ts, zs)





    def evaluate_base_values(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
    ) -> Float[Array, "T n_active"]:
        """
        Evaluate the uncorrected obj at each active index, at each solved
        timestep
        Cols match active_idx order, same shape as evaluate_correction's output,
        """
        def _at(t: Float[Array, ""], z: Float[Array, "D"]) -> Float[Array, "n_active"]:
            obj = self._correction_object(t, z)
            return jnp.stack([obj[i] for i in self.active_idx])
        return jax.vmap(_at)(ts, zs)




    @property
    def correction_labels(self) -> tuple[str, ...]:
        """
        names for active idx, matching evaluate_correction/
        evaluate_base_obj column order.
        """
        if self.interaction_level == "parameter":
            names = self.prior.kinetic_parameter_names
            return tuple(names[i] for i in self.active_idx)
        elif self.interaction_level == "deriv":
            return tuple(self.prior.state_names[i] for i in self.active_idx)
        return tuple(f"process_{i}" for i in self.active_idx)





    def vector_field(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        """
        assembles the vector field
        """
        dzdt = self.physical_rhs(t, z, args)
        return self.t_scale * dzdt


    def nn_input(self,
                 t: Float[Array, ""],
                 z: Float[Array, "D"],
                 ) -> Float[Array, "..."]:
        """
        The input vector the correction networks see at (t, z). The one place
        the input is built, shared by _nn_outputs and nn_input_sensitivity.

        Returns:
            nn_input - see make_nn_input for its length

        Args:
            t - current model time (rescaled)
            z - current state vector, shape (D,)
        """
        # t_scale and periods are only read for t: fourier
        fourier = {}
        if ("t", "fourier") in self.nn_inputs:
            fourier = {"t_scale": self.t_scale, "periods": self.periods}
        return make_nn_input(t, z,
                             nn_inputs=self.nn_inputs,
                             state_names=self.prior.state_names,
                             N=self.N,
                             N_people=self.N_people,
                             **fourier)


    def _nn_outputs(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     ) -> tuple:
        """
        evaluation used by every interaction level.
        """
        x = self.nn_input(t, z)
        return tuple(jnp.squeeze(nn(x)) for nn in self.nn_raw)


    def modulated_processes(self,
                            t: Float[Array, ""],
                            z: Float[Array, "D"],
                            args: Optional[Any] = None,
                            ):
        """
        NN-modulated processes for process/parameter-level UDEs; falls back to
        prior.base_flows for deriv-level UDEs. Used by prediction maps
        """
        if self.interaction_level == "process":
            nn_outs = self._nn_outputs(t, z)
            flows = list(self.prior.base_flows(t, z, args))
            return self.interaction(flows, nn_outs)

        elif self.interaction_level == "parameter":
            nn_outs = self._nn_outputs(t, z)
            names = self.prior.kinetic_parameter_names
            base_values = [getattr(self.prior, n)() for n in names]
            corrected = self.interaction(base_values, nn_outs)
            return self.prior.base_flows(t, z, args, kinetic=tuple(corrected))

        return self.prior.base_flows(t, z, args)   # deriv level: genuinely unmodified


    def physical_rhs(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        """
        This returns the assembled vector field of the UDE

        Returns in physical time, not scaled time
        In BaseUDE the output from this method is multiplied by t_scale.

        Uses one NN per object : len(nn_raw) = len(active_idx)
        """
        if self.interaction_level in ("process", "parameter"):
            mod = self.modulated_processes(t, z, args)
            return self.prior.rhs(t, z, args, *mod)

        elif self.interaction_level == "deriv":  # deriv level — NN corrects assembled dz/dt components
            nn_outs = self._nn_outputs(t, z)
            dzdt = self.prior.derivs(t, z, args)
            return self.interaction(dzdt, nn_outs)

        else:
            # without this an unknown level falls off the end and returns None,
            # which the solver then sees as the vector field. interaction() raises
            raise ValueError(f"Unknown interaction level: {self.interaction_level!r}")
