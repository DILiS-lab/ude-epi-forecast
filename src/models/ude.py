"""
UDE — config-driven Universal Differential Equation assembler for compartment ODEs

A compartment ode/ mechanistic prior has
-latent compartments e.g. S,E,I,R = z[i] ,  dim(z) = D, i.e. D=4 for SEIR , D=3 for SEIS
- processes (flows) f^{i} : z[i] -> z[j].
 .g. for SEIR, f^{1} := beta * S * I  = beta * z[0] * z[2]
(the priors call these flows: prior.base_flows)


A compartment ODE have three levels of structure
- processes (flows),
- derivatives (vector field components),
- kinetic parameters,
The derivs are assembled from linear combinations of the processes


interaction_level : "process"   — NN modifies individual prior processes;
                                    assembled via prior.derivs.
                    "deriv"     — NN modifies the assembled dz/dt vector directly.
                    "parameter" — NN modifies a kinetic rate before it feeds the
                                    process equations.


interaction_type  : "perturbative"   — obj  *  (1 + alpha * link(nn))
                    "additive"       — link(link_inv(obj) + alpha * nn)
                    "replacement"    — link(nn); the prior object is discarded

Only the pairings named in CONSTRUCTIONS (model_utils/ude_consistency.py) are
permitted; level, type and link are chosen together by construction name.


The initial condition for integration is handled as:

z0_raw   -------->  z0_free_raw    ------->  z0
initialise           trainable               latent state
trainable                                    constraints imposed
entries



Requires BaseODE class which gives
-  z0, initial condition ( constraint + transform)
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
from src.models.model_utils.nn_utils import make_nn_input, scale_final_layer_weights
from src.models.model_utils.ude_consistency import construction_factory
from src.models.model_utils.ude_consistency import check_kinetic_params_not_corrected_and_trainable


class UDE(BaseODE):
    """
    UDE with config-driven interaction level and type.
    Inherits prior, nn_raw, active_idx, active_alpha from BaseODE.
    """
    prior: CompartmentModelBase
    nn_raw: tuple[eqx.Module, ...]


    # static: control branches (if/elif)
    # how & where the NN & ODE interact.
    # only `construction` is set from config; the rest are derived from it, so a
    # (level, type) pair outside CONSTRUCTIONS cannot be expressed
    construction:      str = eqx.field(static=True)
    interaction_level: str = eqx.field(static=True)
    interaction_type:  str = eqx.field(static=True)
    link:         Callable = eqx.field(static=True)
    # inverse of `link`, used by additive constructions to move the object into
    # an unconstrained coordinate before the correction is added. None where the
    # construction has no use for it (perturbative, replacement).
    link_inv: Optional[Callable] = eqx.field(static=True)


    # what does the NN see
    nn_input_mode: str = eqx.field(static=True) # time v full_states v normalized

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
        # for z0
        init_strategy: str,
        z0_constraint: str,
        model_input: SeriesData,
        key: jax.Array,
        target_scaler: DataScaler,
        t_scale: float,
        N_model: float,
        # ude parameters
        alpha: tuple,
        construction: str,
        nn_input_mode: str = "full_state",
        autonomous: bool = False,
        transform_cfg: Optional[DictConfig] = None,):
        key_model, key_z0, key_pred = jax.random.split(key, 3)
        key_nn, key_prior = jax.random.split(key_model, 2)

        super().__init__(
            integration=integration,
            prediction=prediction,
            autonomous=autonomous,
            transform_cfg=transform_cfg,
            t_scale=t_scale,
            target_scaler=target_scaler,
            N_model=N_model,
            key_z0=key_z0,
            key_pred=key_pred,
            model_input=model_input,
            init_strategy=init_strategy,
            z0_constraint=z0_constraint,
        )

        #------------------------------------------#
        # Consistent UDE constructions
        #------------------------------------------#
        # construction comes from the config choice xxxx_yyyy
        # this is based on the consistent UDE constructions
        # from this string we extract the interaction level,type and link function
        self.construction = str(construction).lower()
        self.interaction_level, self.interaction_type, self.link, self.link_inv = \
            construction_factory(self.construction)




        #--------------------------------------------#
        # Compartment prior
        #--------------------------------------------#
        self.prior = hydra.utils.instantiate(prior_cfg,
                                             N=self.N,   # scaled
                                             key=key_prior,
                                             )


        #--------------------------------------------#
        #  NN coupling
        #--------------------------------------------#
        self.nn_input_mode = str(nn_input_mode)
        # in config :  alpha = [1.0 , 0.0 , ... ]
        # 1.0 => modulate the object
        # 0.0 => do not correct the object
        # calc active modulation indices, split keys for instantiating nn's
        self.active_alpha, self.active_idx = active_corrections(
            alpha, self.interaction_level, self.interaction_type
        )
        check_kinetic_params_not_corrected_and_trainable(
            self.prior, self.interaction_level, self.active_idx
        )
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

        # f*(1 + alpha*expm1(u)) stays non-negative only at alpha = 1:
        # 1 + 2*expm1(-1) = -0.264. alpha is a 1/0 selector, so refuse anything else
        # rather than let a process go negative mid-training.
        if self.interaction_level == "process" and self.interaction_type == "perturbative":
            not_one = [a for a in active_alpha if a != 1.0]
            if not_one:
                raise ValueError(
                    f"{self.construction} needs alpha entries of 0 or 1 (a selector), "
                    f"got {not_one}: other values let a corrected process go negative."
                )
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
          "replacement"    — obj[i]  = L(nn_i); the prior process at i is
                             discarded, so alpha selects the index but does
                             not scale

        Note the asymmetry in where the link sits. For perturbative and
        replacement the constraint on the corrected object is met by
        constraining the network's output, so L acts on nn_i. For additive it is
        not: adding a non-negative quantity to a positive one keeps it positive,
        but only by forbidding the correction from ever reducing the object, and
        it leaves L(0) as an offset at initialisation. So additive instead moves
        the object into the coordinate where it is unconstrained, adds there, and
        maps back -- admissible for any nn_i, exactly neutral at nn_i = 0, and
        free to move the object in either direction.
        """
        output = jnp.asarray(obj)

        for idx, nn_i, alpha_i in zip(self.active_idx, nn, self.active_alpha):
            # link is set by the construction, not by the NN's final activation
            raw    = jnp.squeeze(nn_i)
            linked = self.link(raw)
            scaled = alpha_i * linked

            if self.interaction_type == "perturbative":
                # f[i]  * (1 + alpha_i * L(nn_i))
                output = output.at[idx].mul(1.0 + scaled)

            elif self.interaction_type == "additive":
                # f[i]  = L(L_inv(f[i]) + alpha_i * nn_i)
                # L/L_inv are the identity at deriv level, where the object is
                # already unconstrained, so this reduces to f[i] + alpha_i*nn_i.
                output = output.at[idx].set(
                    self.link(self.link_inv(output[idx]) + alpha_i * raw)
                )

            elif self.interaction_type == "replacement":
                # f[i]  = L(nn_i). The prior process at i is declared unknown, so
                # there is nothing for alpha to scale against; alpha only
                # decides which indices are active.
                output = output.at[idx].set(linked)

            else:
                raise ValueError(f"Unknown interaction type: {self.interaction_type!r}")
        return output





    def _correction_object(
        self,
        t: Float[Array, ""],
        z: Float[Array, "D"],
    ) -> Float[Array, "n_obj"]:
        """
        The full uncorrected object the construction acts on at (t, z):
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
        Raw network output m_theta(t) at each solved timestep, before the link.
        Diagnostic only: this is not the correction the model applied -- see
        evaluate_correction for that. Cols match active_idx order.
        """
        def _at(t: Float[Array, ""], z: Float[Array, "D"]) -> Float[Array, "n_active"]:
            return jnp.stack(self.nn_outputs(t, z))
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

            base + correction == the corrected object   (correction = corrected - base)

        for every construction, replacement included -- so anything downstream
        can reconstruct the corrected object without knowing the link, alpha,
        or whether the rule was multiplicative.

        Cols match active_idx order.
        """
        def _at(t: Float[Array, ""], z: Float[Array, "D"]) -> Float[Array, "n_active"]:
            obj = self._correction_object(t, z)
            corrected = self.interaction(obj, self.nn_outputs(t, z))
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
        This method is for what the solver actually integrates
        the physical_rhs is the vector field in physical units
        e.g. per day, but if we scale time or transform the latent space
        then the solver needs a appropriately scaled vector field,
        hence the separation of methods.

        """
        if self.transform is None:
            z_phys = z
        else:
            z_phys = self.transform.decode(z)

        dzdt = self.physical_rhs(t, z_phys, args)
        dzdt = self.t_scale * dzdt

        if self.transform is None:
            return dzdt
        return self.transform.pushforward(z_phys, dzdt)


    def nn_outputs(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     ) -> tuple:
        """
        evaluation used by every interaction level.
        """
        x = make_nn_input(t, z, self.autonomous, self.nn_input_mode, N=self.N)
        return tuple(jnp.squeeze(nn(x)) for nn in self.nn_raw)


    def modulated_processes(self,
                            t: Float[Array, ""],
                            z: Float[Array, "D"],
                            args: Optional[Any] = None,
                            ):
        """
        NN-modulated processes for process/parameter-level UDEs; falls back to
        prior.base_flows for deriv-level UDEs.
        For some datasets we want to use the values of the processes,
        as our map between the latent sapce of the UDE and the data set
        Used by prediction maps.

        If it's not either a process level or a parameter level UDE, then it
        must be a derivative level UDE, in which case the processes are unmodified
        and we can just use the processes from the prior
        """
        if self.interaction_level == "process":
            nn_outs = self.nn_outputs(t, z)
            processes = list(self.prior.base_flows(t, z, args))
            return self.interaction(processes, nn_outs)

        elif self.interaction_level == "parameter":
            nn_outs = self.nn_outputs(t, z)
            names = self.prior.kinetic_parameter_names
            base_values = [getattr(self.prior, n)() for n in names]
            corrected = self.interaction(base_values, nn_outs)
            return self.prior.base_flows(t, z, args, kinetic=tuple(corrected))

        return self.prior.base_flows(t, z, args)   # deriv level: unmodified


    def physical_rhs(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        """
        This returns the assembled vector field of the UDE

        Returns in physical time, not scaled time
        In BaseODE the output from this method is multiplied by t_scale.

        Uses one NN per object : len(nn_raw) = len(active_idx)
        """
        if self.interaction_level in ("process", "parameter"):
            mod = self.modulated_processes(t, z, args)
            return self.prior.rhs(t, z, args, *mod)

        elif self.interaction_level == "deriv":  # deriv level — NN corrects assembled dz/dt components
            nn_outs = self.nn_outputs(t, z)
            dzdt = self.prior.derivs(t, z, args)
            return self.interaction(dzdt, nn_outs)

        else:
            # without this an unknown level falls off the end and returns None,
            # which the solver then sees as the vector field. interaction() raises
            raise ValueError(f"Unknown interaction level: {self.interaction_level!r}")
