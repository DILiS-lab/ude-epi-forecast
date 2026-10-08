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
