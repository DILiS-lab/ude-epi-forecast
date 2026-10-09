# Models

This module defines the models of the framework, including:

- Neural ODEs (NODEs) — `mlp.py`
- Universal Differential Equations (UDEs) — `ude.py`
- `model_utils/` — initial conditions, z0 constraints, prediction maps (decoder, latent state observation, incidence), kinetic parameter functions, latent-space transforms, model diagnostics
- `model_builder.py` — builds a model from a run's config (shared by training and loading)

Mechanistic priors (SIR, SEIR, etc.) live in the separate `src/priors/` package.

## Building and loading models

`build_model(cfg, exp_data, key)` turns a config, plus the values worked out from the data (time scale, scaler, N), into an untrained Equinox model. It is kept in its own module because we want to be able to load previously trained models: `run_forecast.py` calls it before training, and loading calls it to rebuild a model of exactly the same shape, then fills in the saved weights (`.eqx`). With one shared function, a saved model always fits the model it is loaded into.

## Design

We utilise base classes to make the individual model scripts shorter and keep common features centralised in base classes

- BaseODE
- UDE

### BaseODE

This base class handles the integration parameters, autonomous, some useful static methods, finiteness checks, solve, `__call__` and enforces the presence of; vector_field, prediction

### UDE

Combines a mechanistic prior (from `src/priors/`) with a neural network correction. Two config fields control how the NN contributes:

- `interaction_level`: process (NN modifies individual prior process (movement of population form one compartment to another); dz/dt assembled via `prior.derivs`), `parameter` (NN modifies a kinetic parameter before assembly), or `deriv` (NN modifies the assembled dz/dt directly)
- `interaction_type`: `perturbative` (`process * (1 + nn)`), `additive` ( process` + nn`), or `replacement` (`process = nn`)
