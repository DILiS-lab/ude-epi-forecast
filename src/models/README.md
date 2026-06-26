# Models

This module defines the models of the framework, including:

- Neural ODEs (NODEs) — `mlp.py`
- Universal Differential Equations (UDEs) — `modular_ude.py`
- Neural Controlled Differential Equations (NCDEs) — `ncde.py`, `ncde_ude.py`
- `model_utils/` — initial conditions, z0 constraints, prediction maps (decoder, latent state observation, incidence), kinetic parameter functions, latent-space transforms, model diagnostics

Mechanistic priors (SIR, SEIR, etc.) live in the separate `src/priors/` package.

## Design

We utilise base classes to make the individual model scripts shorter and keep common features centralised in base classes

- BaseODE
- ModularUDE
- NcdeNode / NcdeUde

### BaseODE

This base class handles the integration parameters, autonomous, some useful static methods, finiteness checks, solve, `__call__` and enforces the presence of; vector_field, prediction

### ModularUDE

Combines a mechanistic prior (from `src/priors/`) with a neural network correction. Two config fields control how the NN contributes:

- `interaction_level`: `flow` (NN modifies individual prior flows; dz/dt assembled via `prior.derivs`) or `deriv` (NN modifies the assembled dz/dt directly)
- `interaction_type`: `multiplicative` (`flow * (1 + alpha * nn)`), `additive` (`flow + alpha * nn`), or `replacement` (`flow = nn`)

### NcdeNode / NcdeUde

Neural and hybrid controlled differential equations driven by an interpolated control path.

## Mechanistic priors (`src/priors/`)

`MechanicalPriorBase` is the shared base class. Implemented priors:

- SI, SIS, SIR, SIRS, SIRD, SIRV
- SEIR, SEIRS, SEIS, SEIRD
- SIAR, SEIAR, SEPIAR (WIP, no config yet)
- Lotka-Volterra
