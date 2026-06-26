# Neural Differential Equation Framework for Time-Series Modelling

This project implements a modular framework for neural differential equations, including:

- Neural ODEs (NODEs)
- Universal Differential Equations (UDEs)
- Neural Controlled Differential Equations (NCDEs)

with a focus on time series forecasting in epidemiology.

 We have declared classes for many standard mechanical priors ( SIR, SEIR, SIRS, SEIRS,  SIAR, SEIAR, Lotka-Volterra ). These priors can be utilised for Flow-like UDEs as well as Additive UDEs.

The core design separates:

- configuration
- mechanistic priors
- neural components
- data preprocessing
- model construction and prediction
- training orchestration
- logging, analysis, and reporting

 This enables flexible combinations of physics-informed and purely data-driven models.

## Dependencies

The framework is built on the following core libraries:

- [JAX](https://jax.readthedocs.io/) — array computing and automatic differentiation
- [Equinox](https://docs.kidger.site/equinox/) — lightweight neural network library for JAX
- [Diffrax](https://docs.kidger.site/diffrax/) — numerical solvers for differential equations
- [Optax](https://optax.readthedocs.io/) — gradient-based optimisation
- [Hydra](https://hydra.cc/) — composable configuration system
- [Pandas](https://pandas.pydata.org/) — data manipulation
- [Weights &amp; Biases (W\&B)](https://wandb.ai/) — experiment tracking and logging

---

## Mathematical formulation

We summarise the three model classes implemented in this repository.

### Neural ODE (NODE)

A neural ODE defines a latent dynamical system:

$$
\frac{dz}{dt} = F_\theta(t, z(t)), \quad z(0) = z_0
$$

with solution

$$
z(t) = z_0 + \int_0^t F_\theta(s, z(s)) \, ds
$$

---

### Universal Differential Equation (UDE)

Hybrid models combine a mechanistic prior with a neural correction:

**Additive UDE**

$$
\frac{dz}{dt} =  F_{prior}(t,z) +  F_\theta(t, z(t))
$$

**Flow-based UDE**

$$
f^{(i)}_{mod} = f^{(i)}_{prior} \cdot     m_{\theta,i}(t,z)
$$

---

### Neural Controlled Differential Equation (NCDE)

In an NCDE, dynamics are driven by an external control path \( X(t) \):

$$
dz_t = F_\theta(t, z_t)\, dX_t
$$

or equivalently

$$
z(t) = z_0 + \int_0^t F_\theta(s, z(s)) \, dX_s
$$

---

## Research focus

- Forecasting epidemiological time series (e.g. COVID-19)
- Comparing mechanistic, neural, and hybrid models
- Analysing the role of informed machine learning

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

### 1. Install uv

If you don't have `uv` installed yet:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Install dependencies

From the project root, run one of the below. This creates a virtual environment (`.venv/`) and installs all dependencies. `uv` will automatically download the right Python version if needed. Choose the variant that matches your hardware:

```bash
uv sync                  # CPU / Apple Silicon (default)
uv sync --extra cuda12   # NVIDIA GPU with CUDA 12
uv sync --extra tpu      # Google Cloud TPU
```

We also provide Conda environment file.

```bash
conda env create -f node_20_3.yml
conda activate <env-name>
```

### 3. Run an experiment

```bash
uv run python run_forecast.py
```

This runs the default configuration.

With hydra we can easily overwrite parameters without having to make new configurationf files

## Hydra

```bash
uv run python run_forecast.py training.num_epochs=200
```

You can all override several configs at once

```bash
uv run python run_forecast.py presets=covid_seir
```

where the preset is of the form

```bash
# @package _global_
preset_name: covid_seir
defaults:
  - /models: ude_flow
  - /priors: seir
  - /data: covid_counts_max
  - /experiments: frac_holdout
  - /solvers: tsit5
  - /training: standard
```

Results are saved under `outputs/` (single runs) or `multirun/` (sweeps).

> Note: The `outputs/` directory is not tracked by Git and is intended for local experiment results only.

## Experiment tracking with Weights & Biases

The project supports optional experiment tracking via [W&amp;B](https://wandb.ai/). Logging is controlled in the experiment config file.

### Setup

1. Log in (one-time):
   ```bash
   wandb login
   ```

## Repository Structure

```
├── configs/                      # Hydra configuration files
│   ├── config.yaml               # Root config entry point
│   ├── data/                     # Data source and scaling configs
│   ├── experiments/              # Experiment configs (frac_holdout, forecast)
│   ├── launchers/                # Execution backend configs (local, slurm)
│   ├── models/                   # Model architecture configs
│   │   ├── pure_prior.yaml       # Pure mechanistic prior (baseline)
│   │   ├── derivs_add.yaml       # Additive deriv-level UDE
│   │   ├── ude_flow.yaml         # Flow-modulation UDE
│   │   ├── ude_state.yaml        # Deriv-modulation UDE
│   │   ├── ude_uq.yaml           # UDE with uncertainty quantification
│   │   ├── mlp.yaml              # Pure MLP (baseline)
│   │   ├── mlp_uq.yaml           # Pure MLP with uncertainty quantification
│   │   ├── ncde_node.yaml        # Neural CDE
│   │   └── ncde_ude.yaml         # Neural CDE hybrid UDE
│   ├── priors/                   # Mechanistic prior configs (SI, SIS, SIR, SIRS, SIRD, SIRV,
│   │                              #   SEIR, SEIRS, SEIS, SEIRD, SIAR, SEIAR, none)
│   ├── presets/                  # Full experiment presets (basic_run, covid_seir, prior_scan, etc.)
│   ├── solvers/                  # ODE solver configs (e.g., tsit5)
│   └── training/                 # Training strategy configs (standard, curriculum, monte_carlo, etc.)
├── data/                         # Raw and processed datasets
│   ├── covid/                    # COVID-19 case count data
│   ├── owid_covid/               # Our World in Data COVID case/death data
│   ├── pred_prey/                # Lynx-hare predator-prey data (Lotka-Volterra)
│   ├── simbaml_synthetic/        # Synthetic SIR/SEIR data
│   └── synthetic_seir/           # Synthetic SEIR data
├── src/                          # Core source code
│   ├── data/                     # Data loading, preprocessing, and scaling
│   ├── models/                   # Model definitions
│   │   ├── base_ode.py           # Base ODE class (integration, z0, prediction)
│   │   ├── modular_ude.py        # Config-driven UDE (additive/multiplicative, flow/deriv level)
│   │   ├── ncde.py                # Neural CDE
│   │   ├── ncde_ude.py            # Neural CDE hybrid UDE
│   │   ├── mlp.py                 # Pure MLP neural ODE
│   │   └── model_utils/           # Initial conditions, z0 constraints, prediction maps,
│   │                               #   kinetic parameter functions, latent-space transforms, diagnostics
│   ├── priors/                   # Mechanistic prior classes (SI, SIS, SIR, SIRS, SIRD, SIRV,
│   │                              #   SEIR, SEIRS, SEIS, SEIRD, SIAR, SEIAR, SEPIAR, Lotka-Volterra)
│   ├── training/                 # Training orchestrator, runner, loss functions, strategies
│   └── utils/                    # Plotting, logging, saving, post-run analysis
├── hydra_aggregators/            # Utilities for aggregating local Hydra multirun outputs
├── wandb_sweeps/                 # W&B sweep config files and result aggregator
├── notebooks/                    # Jupyter notebooks for data exploration and analysis
├── documents/                    # PDF guide and LaTeX source
├── tests/                        # Pytest unit tests
├── scripts/                      # Standalone helper scripts (e.g. repo tree generation)
├── outputs/                      # Single-run outputs (auto-generated by Hydra, not tracked)
├── multirun/                     # Multirun sweep outputs (auto-generated by Hydra, not tracked)
├── run_forecast.py               # Main entry point
└── pyproject.toml                # Project dependencies
```

## Documentation

A detailed repository guide is available in:

- `documents/node_guide.pdf`

This includes:

- mathematical background (NODE, UDE, NCDE)
- repository guide
- usage instructions with some examples
