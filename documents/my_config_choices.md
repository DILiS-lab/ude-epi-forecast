# My Configuration Choices

Walked through the design-choice inventory in [pipeline_reference.md](pipeline_reference.md)
one variable at a time. This records what was picked and why, where a reason was given.

## Classification

Two axes. The domain a knob belongs to, and whether it is set by us or by the optimiser.

| Group | Encompasses | Trainable |
|---|---|---|
| **Physical model** | prior, `N`, parameterisation of each rate, `z0` `init_strategy` and `z0_constraint` | the kinetic rates, `z0` |
| **Neural network** | width, depth, activation, `nn_input_mode`, `autonomous` | the weights |
| **Training** | lr, schedule, strategy, epochs, loss, patience | — |
| **ODE solver** | solver, `rtol`, `atol`, `dt0`, `max_steps`, adjoint | — |

The physical model and the network each have a chosen shape and a learned content; training
and solver are chosen all the way down.

Note that `z0` is where "trainable" misleads most: it is a trainable leaf, but under a
squared-error loss the first observation carries a negligible share of the total, so the
data barely constrains it.

Two things still to place:

- **`alpha`.** Lives in the prior config but is neither physical nor neural: it is the
  *coupling*, deciding which flows the network may touch.
- **Data scaling** (`y_scaler`, `observation_space`). In none of the four, yet `y_scaler`
  sets the units every other number lives in.

## Choices

| Variable | Choice | Reason / notes |
|---|---|---|
| `y_scaler` (target scaling) | `max` | Default across most shipped datasets. |
| `time_scaling` | `max` | Default; anchors `t_scale` to train_end in forecast mode. |
| Experiment split mode | `forecast` | Fixed train window + fixed-horizon forecast, rather than a fractional holdout. |
| Architecture | `ude_parameter` | NN corrects a kinetic parameter (e.g. beta(t)) rather than a flow or the raw derivative. |
| NN `width_size` | `64` | Shipped default for all UDE architectures. |
| NN `depth` | `3` | **Deviates from `ude_parameter.yaml`'s shipped default of 2** — matches the plain `mlp`/`mlp_uq` baseline's depth instead. |
| NN `activation` | `tanh` | Only activation actually wired up in any shipped config. |
| `nn_input_mode` | `full_state` | NN sees `[t, z]` (full latent state + time). Shipped default. |
| `autonomous` | `false` | Non-autonomous `f(t,z)` — NN input includes time. Shipped default. |
| `interaction_type` | `perturbative` | **Deviates from `ude_parameter.yaml`'s shipped default of `additive`** — `param *= (1 + alpha·nn)` instead of `param += alpha·nn`. |
| `use_final_bias` | `false` (no final bias) | Matches shipped default for every UDE correction NN (`ude_flow`/`ude_derivs`/`ude_parameter`/`ude_uq`) — the final `Linear` layer has no bias term, so the NN's raw output is purely `W·h` with no learned constant offset. |
| Kinetic-parameter raw initialization | **Deferred to Mia** | `BoundedConstant` (the chosen beta parameterization) has no `init_scale` knob — raw param is always `N(0,1)`, hardcoded in `kinetic_params.py`. Left open rather than deciding unilaterally whether to switch parameterization, leave as-is, or request a code change. |
| Prior | **All (scanned)** | Wants a `prior_scan`-style multirun across priors rather than a single fixed one. ⚠ Only `si`, `sir`, `sir_const`, `seir`, `seis`, `seiar`, `sir_quad` are actually functional as shipped — `sis`, `sirs`, `seirs`, `siar` reference the unimplemented `BoundedBelowConstant` class and would need fixing (or excluding) before they could be included in the scan. |
| beta kinetic parameterization | `BoundedConstant` | Constant-in-time, bounded via sigmoid — would need to override each scanned prior's default `beta_model` (several ship with `GeneralizedLogistic` instead). |
| `z0` init_strategy | **Leaning data-derived — not finalized** | **Reasoning given**: "Data derived sounds good, but we need more discussion about this and we need to be explicit about our choice." Leaning toward `sir_data`/`seiar_syn_data`-style seeding from `obs[0]` over the shipped per-prior mix (random for `si`/`sir`/`seis`, `normal()-10.0` offset for `seir`). Not finalized — `si`/`sis` have **no data-derived init implemented at all** (only `si_rand` exists for 2-compartment models), so a uniform "data-derived" policy can't be applied as-is across the full prior scan without either adding a new init function or falling back to random for those two. |
| Latent-space transform | `none` | **Reasoning given**: since `y_scaler=max` already scales the observation/data space, and the latent state `z` lives in that same scaled space via `target_scaler`, this is treated as equivalent in effect to applying a scaling transform on the latent space directly — a separate `LogTransform`/`IndexedLogTransform` wasn't seen as adding anything on top of that. |
| Loss function | `mse` | **Reasoning given**: "MSE works the best based on Mia's experience. NLL is cool for UQ but this needs to be discussed later." — `nll` explicitly parked as a future discussion for a UQ-focused run, not rejected outright. |
| LR schedule | `exponential_decay` | Shipped default (`standard`/`curriculum`/`two_stage`/`standard_uncertainty` all use it) over `cosine_decay_schedule`. |
| Training strategy | `standard`, with `curriculum` as fallback | **Reasoning given**: "Ideally standard, curriculum if standard blows up." — curriculum treated as a stability rescue, not a first choice. |
| `num_epochs` | `5000` | `standard.yaml`'s shipped default. |

## Not asked (only one implemented option — no real choice)

- **Solver**: `diffrax.Tsit5` — the only solver file shipped (`configs/solvers/tsit5.yaml`).
- **Optimizer**: `optax.adam` — the only optimizer wired up in any shipped training config.
- **Adjoint method**: `diffrax.DirectAdjoint()` — hardcoded in `base_ode.py`, not exposed via config at all.

## Open items flagged during the walkthrough

1. The prior scan needs either a fix for `BoundedBelowConstant`/`RandomConstant`/`MLPKinetic`
   in `src/priors/kinetic_params.py`, or those four broken prior configs excluded from the sweep.
2. Loss function choice between `mse` and `nll` (for UQ) is explicitly left open pending
   further discussion.
3. `interaction_type=perturbative` + `interaction_level=parameter` is a valid but non-default
   combination for `ude_parameter` — worth double-checking against `smoke_ude_interactions`-style
   results before committing, since the shipped default (`additive`) was presumably chosen for a reason.
4. Kinetic-parameter raw initialization (`BoundedConstant`'s fixed `N(0,1)`, no `init_scale`
   knob) is explicitly deferred to Mia — decide whether to leave as shipped, switch beta to a
   parameterization that does expose `init_scale` (`AsymmetricGaussian`/`DoubleLogistic`), or
   request `init_scale` be added to `BoundedConstant`/`GeneralizedLogistic` in `kinetic_params.py`.
5. `z0` init_strategy: needs an explicit, documented decision on data-derived vs. per-prior-default
   vs. random, plus a resolution for `si`/`sis` (no data-derived init function exists for
   2-compartment models — would need a new `si_data`/`sis_data` function in
   `initial_conditions.py`, or an explicit fallback-to-random carve-out, before "data-derived
   everywhere" is actually achievable across the full prior scan).
