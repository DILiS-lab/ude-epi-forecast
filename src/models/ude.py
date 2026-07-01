"""
ModularFlowUDE — config-driven UDE interaction for compartment ODEs
A mechanical prior has latent compartments e.g. S,E,I,R = z of dim(z) = D
and flows f^{i} : z[i] -> z[j].  e.g. for SEIR, f^{1} := beta * S * I : S=z[0] --> E=z[1]


A compartment ODE have two levels of structure ; flows , derivs (vector field components)
The derivs are assembled from linear combinations of the flows

e.g. SEIR
F^{2} = dI = f^{1} - f^{2} = incidence - progression.

We can use neural networks to contribute to either;
1)  f's  - flows
2) F's,  - vector field

Then we have three choices of how to do it
1) perturbatively (f*(1+alpha·m_θ)) or as a gate (f*m_θ)
2) additively
3) full replacement ( we drop our chosen object, drop it, and use a NN instead)


interaction_level : "flow"  — NN modifies individual prior flows; dz/dt
                                assembled via prior.derivs.
                    "state" — NN modifies the assembled dz/dt vector directly.

interaction_type  : "perturbative"   — flow  *  (1 + alpha * nn)
                    "gating"         — flow  *  nn
                    "additive"       — flow  + alpha * nn
                    "replacement"    — flow  = nn

All integration, prior initialisation, key management, neural network is handled in BaseUDE


e.g. additive deriv
    dz/dt = F_v
where the vector field on the rhs is given by
 F_v = alpha_prior^{i} * f_prior^{(i)} +  alpha_nn^{i} * f_nn^{(i)}.

 e.g. perturbative flow

f^{i} * m^{i}_{theta_{i}}, and then assembles the rhs of the differential equation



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
from typing import Any, Optional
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


class UDE(BaseODE):
    """
    UDE with config-driven interaction level and type.
    Inherits prior, nn_raw, active_idx, active_alpha from BaseODE.
    """
    prior: CompartmentModelBase
    nn_raw: tuple[eqx.Module, ...]


    # static: control branches (if/elif)
    # how & where the NN & ODE interact
    interaction_type:  str = eqx.field(static=True)
    interaction_level: str = eqx.field(static=True)

    # what does the NN see
    nn_input_mode: str = eqx.field(static=True) # time v full_states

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
        interaction_level: str,
        interaction_type: str ,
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

        self.interaction_level = str(interaction_level).lower()
        self.interaction_type  = str(interaction_type).lower()



        #--------------------------------------------#
        # Compartment prior
        #--------------------------------------------#
        self.prior = hydra.utils.instantiate(prior_cfg,
                                             N=self.N,   # scaled
                                             t_scale=self.t_scale,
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
        self.active_alpha, self.active_idx = self._init_active_correct(alpha)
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






    def interaction(self,
                    obj,
                    nn: tuple,
                    active_alpha: tuple[float, ...],
                    active_idx: tuple[int, ...],
                    ):
        """
        Apply NN interaction to obj at the active indices on compartment models

        interaction_level: (  where )
          "flow"       — obj is a list of scalar flows; assembled via prior.rhs
          "deriv"      — obj is a jnp.ndarray of shape (D,)
          "parameter"  — obj is a list of kinetic parameter values at time t;
                         assembled via prior.base_flows(kinetic=...)

        interaction_type: (  how )
          "perturbative"   — obj[i]  * (1 + alpha_i * nn_i)
          "gating"         — obj[i]  * nn_i
          "additive"       — obj[i]  + alpha_i * nn_i
          "replacement"    — obj[i]  = nn_i
        """
        if self.interaction_level == "deriv":
            output = obj

            for idx, nn_i, alpha_i in zip(active_idx, nn, active_alpha):
                scaled = alpha_i * jnp.squeeze(nn_i)

                if self.interaction_type == "perturbative":
                    # F[i]  * (1 + alpha_i * nn_i)
                    output = output.at[idx].mul(1.0 + scaled)

                elif self.interaction_type == "gating":
                    # F[i] * nn_i
                    output = output.at[idx].mul(jnp.squeeze(nn_i))

                elif self.interaction_type == "additive":
                    output = output.at[idx].add(scaled)

                elif self.interaction_type == "replacement":
                    # due to jax immutability
                    output = output.at[idx].set(jnp.squeeze(nn_i))
                else:
                    raise ValueError(f"Unknown interaction type: {self.interaction_type!r}")



        elif self.interaction_level == "flow": # or process
            output = list(obj)

            for idx, nn_i, alpha_i in zip(active_idx, nn, active_alpha):
                scaled = alpha_i * jnp.squeeze(nn_i)

                if self.interaction_type == "perturbative":
                    # f[i]  * (1 + alpha_i * nn_i)
                    output[idx] = obj[idx] * (1.0 + scaled)

                elif self.interaction_type == "gating":
                    output[idx] = obj[idx] * jnp.squeeze(nn_i)

                elif self.interaction_type == "additive":
                    # f[i]  * (1 + alpha_i * nn_i)
                    output[idx] = obj[idx] + scaled

                elif self.interaction_type == "replacement":
                    output[idx] = jnp.squeeze(nn_i)
                else:
                    raise ValueError(f"Unknown interaction type: {self.interaction_type!r}")

        elif self.interaction_level == "parameter":
            output = list(obj)

            for idx, nn_i, alpha_i in zip(active_idx, nn, active_alpha):
                scaled = alpha_i * jnp.squeeze(nn_i)

                if self.interaction_type == "perturbative":
                    # f[i]  * (1 + alpha_i * nn_i)
                    output[idx] = obj[idx] * (1.0 + scaled)

                elif self.interaction_type == "gating":
                    output[idx] = obj[idx] * jnp.squeeze(nn_i)

                elif self.interaction_type == "additive":
                    # f[i]  * (1 + alpha_i * nn_i)
                    output[idx] = obj[idx] + scaled

                elif self.interaction_type == "replacement":
                    output[idx] = jnp.squeeze(nn_i)
                else:
                    raise ValueError(f"Unknown interaction type: {self.interaction_type!r}")


        else:
            raise ValueError(
                f"Unknown interaction level: {self.interaction_level!r}. "
                f"Expected 'flow' / 'deriv' / 'parameter'.")

        return output




    def nn_ode_coupling(self, obj,  nn: tuple):
        """
        any level of the ode can be corrected the same so
        we make a generic method for it
        """
        output = jnp.asarray(obj)

        for idx, nn_i, alpha_i in zip(self.active_idx, nn, self.active_alpha):
            scaled = alpha_i * jnp.squeeze(nn_i)

            if self.interaction_type == "perturbative":
                # f[i]  * (1 + alpha_i * nn_i)
                output = output.at[idx].mul(1.0 + scaled)

            elif self.interaction_type == "gating":
                output = output.at[idx].mul(jnp.squeeze(nn_i))

            elif self.interaction_type == "additive":
                # f[i]  * (1 + alpha_i * nn_i)
                output = output.at[idx].add(scaled)

            elif self.interaction_type == "replacement":
                output = output.at[idx].set(jnp.squeeze(nn_i))
            else:
                raise ValueError(f"Unknown interaction type: {self.interaction_type!r}")
        return output

    def evaluate_correction(
        self,
        ts: Float[Array, "T"],
        zs: Float[Array, "T D"],
    ) -> Float[Array, "T n_active"]:
        """
        Evaluate m_theta(t) at each solved timestep. Cols match active_idx order.
        """
        def _at(t: Float[Array, ""], z: Float[Array, "D"]) -> Float[Array, "n_active"]:
            return jnp.stack(self._nn_outputs(t, z))
        return jax.vmap(_at)(ts, zs)


    def vector_field(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     args: Optional[Any] = None,
                     ) -> Float[Array, "D"]:
        """
        assembles the vector field
        """
        if self.transform is None:
            z_phys = z
        else:
            z_phys = self.transform.decode(z)

        # z_phys = jnp.maximum(z_phys, 0.0)  # hard clamp
        dzdt = self.physical_rhs(t, z_phys, args)
        dzdt = self.t_scale * dzdt

        if self.transform is None:
            return dzdt
        return self.transform.pushforward(z_phys, dzdt)


    def _nn_outputs(self,
                     t: Float[Array, ""],
                     z: Float[Array, "D"],
                     ) -> tuple:
        """
        evaluation used by every interaction level.
        """
        x = make_nn_input(t, z, self.autonomous, self.nn_input_mode)
        return tuple(jnp.squeeze(nn(x)) for nn in self.nn_raw)


    def modulated_flows(self,
                        t: Float[Array, ""],
                        z: Float[Array, "D"],
                        args: Optional[Any] = None,
                        ):
        """
        NN-modulated flows for flow/parameter-level UDEs; falls back to
        prior.base_flows for deriv-level UDEs. Used by prediction maps
        """
        if self.interaction_level == "flow":
            nn_outs = self._nn_outputs(t, z)
            flows = list(self.prior.base_flows(t, z, args))
            return self.interaction(flows, nn_outs, self.active_alpha, self.active_idx)

        elif self.interaction_level == "parameter":
            nn_outs = self._nn_outputs(t, z)
            names = self.prior.kinetic_parameter_names
            base_values = [getattr(self.prior, f"{n}_model")(t) for n in names]
            corrected = self.interaction(base_values, nn_outs, self.active_alpha, self.active_idx)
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
        if self.interaction_level in ("flow", "parameter"):
            mod = self.modulated_flows(t, z, args)
            return self.prior.rhs(t, z, args, *mod)

        elif self.interaction_level == "deriv":  # deriv level — NN corrects assembled dz/dt components
            nn_outs = self._nn_outputs(t, z)
            dzdt = self.prior.derivs(t, z, args)
            return self.interaction(dzdt, nn_outs, self.active_alpha, self.active_idx)
