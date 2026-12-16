# Models

This module defines the models of the framework, including:

- Neural ODEs (NODEs) — `mlp.py`
- Universal Differential Equations (UDEs) — `ude.py`
- `model_utils/` — initial conditions, z0 constraints, prediction maps (decoder, latent state observation, incidence), kinetic parameter functions, model diagnostics
- `model_builder.py` — builds a model from a run's config (shared by training and loading)

Mechanistic priors (SIR, SEIR, etc.) live in the separate `src/priors/` package.

## Building and loading models

`build_model(cfg, exp_data, key)` turns a config, plus the values worked out from the data (time scale, scaler, N), into an untrained Equinox model. It is kept in its own module because we want to be able to load previously trained models: `main.py` calls it before training, and loading calls it to rebuild a model of exactly the same shape, then fills in the saved weights (`.eqx`). With one shared function, a saved model always fits the model it is loaded into.

It also fills in the data keywords of a z0 block from the training data, in people: `value: first_obs` (y[0]) and `scale: max_obs` (the training max). NODE only.

## Design

We utilise base classes to make the individual model scripts shorter and keep common features centralised in base classes

- BaseODE
- UDE

### BaseODE

This base class handles the integration parameters, autonomous, some useful static methods, finiteness checks, solve, `__call__` and enforces the presence of; vector_field, prediction

`solve` saves the ODE on the window's solver grid (`model_input.grid_ts`, every `data.time.grid_step` days from the first training observation), not only at the observation times. `__call__` applies the prediction map once on the whole grid (`preds_grid`), then `predict_obs(preds_grid, model_input)` keeps the values at the observation days (`model_input.obs_end`); the post-run analysis uses the same two steps. See the [guidebook](../../documents/ude_repo_guidebook.pdf)'s "Observation times and the solver grid" section for a worked example.

### UDE

Combines a mechanistic prior (from `src/priors/`) with a neural network correction. The architecture config names a `construction`, which fixes where the NN acts (level), how (type) and the link applied to its raw output `u` (the NN has no final activation):

| construction | corrected object | stays in |
|---|---|---|
| `process_perturbative` | `f * (1 + alpha * expm1(u))`, i.e. `f * exp(u)` at alpha = 1 | positive |
| `process_replacement` | `softplus(u)`; the prior process is discarded | positive |
| `parameter_perturbative` | `L + (U - L) * sigmoid(logit(p) + alpha * u)` | the parameter's (lower, upper) |
| `parameter_additive` | `L + softplus(x) - softplus(x - (U - L))`, `x = link_inv(p) + alpha * u` | the parameter's (lower, upper) |
| `derivative_additive` | `dz/dt + alpha * u` | any real (does not conserve N) |
| `none` | no correction (pure prior) | — |

Process and parameter corrections are assembled through the prior (`prior.rhs`), so they conserve N. The table and links live in `model_utils/ude_consistency.py`; see the guidebook's "Named constructions" section for the formulas and their inverses.
