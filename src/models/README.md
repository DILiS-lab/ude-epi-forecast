# Models

This module defines the models of the framework, including:

- Neural ODEs (NODEs) — `mlp.py`
- Universal Differential Equations (UDEs) — `ude.py`
- `model_utils/` — initial conditions, z0 constraints, prediction maps (decoder, latent state observation, incidence), kinetic parameter functions, latent-space transforms, model diagnostics

Mechanistic priors (SIR, SEIR, etc.) live in the separate `src/priors/` package.

## Design

We utilise base classes to make the individual model scripts shorter and keep common features centralised in base classes

- BaseODE
- UDE

### BaseODE

This base class handles the integration parameters, autonomous, some useful static methods, finiteness checks, solve, `__call__` and enforces the presence of; vector_field, prediction

### UDE

Combines a mechanistic prior (from `src/priors/`) with a neural network correction. One config field, `construction`, names one of five valid combinations of level, interaction and link:

- `process_perturbative`: `f * (1 + alpha * expm1(u))`
- `parameter_perturbative`: `p * (1 + alpha * expm1(u))`
- `parameter_additive`: `p + alpha * softplus(u)`
- `process_replacement`: `f -> softplus(u)` — the prior flow is discarded, so `alpha` selects which flows are replaced but does not scale the replacement
- `derivative_additive`: `dz + alpha * u`

Plus `none` for `pure_prior`. The other combinations are invalid (see `documents/mia_results.tex`) and have no name. The set lives in `CONSTRUCTIONS` in `model_utils/ude_consistency.py`.

The link is applied in `UDE.interaction`, not as the network's `final_activation`, so the NN is identical across a construction sweep.
