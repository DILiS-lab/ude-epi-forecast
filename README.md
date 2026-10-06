# Neural Differential Equation Framework for Time-Series Modelling

This project implements a modular framework for neural differential equations, including:

- Neural ODEs (NODEs)
- Universal Differential Equations (UDEs)

with a focus on time series forecasting in epidemiology.

 We have declared classes for many standard mechanistic priors (SI, SIS, SIR, SIRS, SEIS, SEIR, SEIRS, SIAR, SEIAR, SEPIAR).

The core design separates:

- configuration
- mechanistic priors
- neural components
- data preprocessing
- model construction and prediction
- training orchestration
- logging, analysis, and reporting

 This enables flexible combinations of informed and purely data-driven models.


This repository is an application of the [github.com/Miaza235/neural_ode](https://github.com/Miaza235/neural_ode) framework to epidemiological forecasting.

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

Our repository is focused on universal differential equations, which combine neural differential equations and mechanistic ordinary differential equations

### Neural ODE (NODE)

A neural ODE defines a dynamical system:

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

**Additive derivative correcting UDE**

$$
\frac{dz}{dt} =  F_{prior}(t,z) +  F_\theta(t, z(t))
$$

**Multiplicative process correcting UDE**

$$
f^{(i)}_{mod} = f^{(i)}_{prior} \cdot     m_{\theta,i}(t,z)
$$

---

## Research focus

- Forecasting epidemiological time series (e.g. COVID-19)
- Comparing mechanistic, neural, and hybrid models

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
uv run python run_forecast.py presets=basic_run
```

where the preset is of the form

```bash
# @package _global_
preset_name: covid_seir
defaults:
  - /architecture: process_perturbative
  - /priors: seir
  - /data: covid_counts_max
  - /experiments: frac_holdout
  - /solvers: tsit5
  - /training: standard
```

Results are saved under `outputs/` (single runs) or `multirun/` (sweeps).

> Note: The `outputs/` directory is not tracked by Git and is intended for local experiment results only.

## Experiment tracking with Weights & Biases and MLflow

The project supports optional experiment tracking via [W&amp;B](https://wandb.ai/) as well as MLflow. Logging to either is controlled in the experiment config file.

### Setup

1. Log in (one-time):
   ```bash
   wandb login
   ```

## Repository Structure

```
├── configs/                      # Hydra configuration files
│   ├── config.yaml               # Root config entry point
│   ├── architecture/             # Model architecture configs
│   │   ├── pure_prior.yaml       # Pure mechanistic prior (baseline)
│   │   ├── process_perturbative.yaml # Process-modulation UDE
│   │   ├── derivative_additive.yaml  # Deriv-modulation UDE
│   │   ├── ude_uq.yaml           # UDE with uncertainty quantification
│   │   ├── mlp.yaml              # Pure MLP (baseline)
│   │   └── mlp_uq.yaml           # Pure MLP with uncertainty quantification
│   ├── data/                     # Data source and scaling configs
│   ├── experiments/              # Experiment configs (frac_holdout, forecast)
│   ├── launchers/                # Execution backend configs (local, slurm)
│   ├── priors/                   # Mechanistic prior configs (SI, SIS, SIR, SIRS,
│   │                              #   SEIR, SEIRS, SEIS, SIAR, SEIAR, none)
│   ├── presets/                  # Full experiment presets (basic_run, prior_scan, etc.)
│   ├── scripts/                  # Configs for standalone scripts (e.g. gen_prior.yaml)
│   ├── solvers/                  # ODE solver configs (e.g., tsit5)
│   └── training/                 # Training strategy configs (standard, curriculum, two_stage, etc.)
├── data/                         # Raw and processed datasets
│   ├── covid/                    # COVID-19 case count data
│   ├── simbaml_synthetic/        # Synthetic SIR/SEIR data
│   └── synthetic_seir/           # Synthetic SEIR data
├── src/                          # Core source code
│   ├── data/                     # Data loading, preprocessing, and scaling
│   ├── models/                   # Model definitions
│   │   ├── base_ode.py           # Base ODE class (integration, z0, prediction)
│   │   ├── ude.py                # Config-driven UDE (additive/multiplicative, flow/deriv level)
│   │   ├── mlp.py                # Pure MLP neural ODE
│   │   └── model_utils/          # Initial conditions, z0 constraints, prediction maps,
│   │                              #   kinetic parameter functions, latent-space transforms, diagnostics
│   ├── priors/                   # Mechanistic prior classes (SI, SIS, SIR, SIRS,
│   │                              #   SEIR, SEIRS, SEIS, SIAR, SEIAR, SEPIAR)
│   ├── training/                 # Training orchestrator, runner, loss functions, strategies
│   └── utils/                    # Plotting, logging, saving, post-run analysis,
│                                  #   and aggregation of local Hydra multirun outputs
├── wandb_sweeps/                 # W&B sweep config files and result aggregator
├── notebooks/                    # Jupyter notebooks for analysis
├── documents/                    # PDF guide and LaTeX source
├── tests/                        # Pytest unit tests
├── outputs/                      # Single-run outputs (auto-generated by Hydra, not tracked)
├── multirun/                     # Multirun sweep outputs (auto-generated by Hydra, not tracked)
├── run_forecast.py               # Main entry point
└── pyproject.toml                # Project dependencies
```

## Documentation

A detailed repository guide is available in:

- `documents/ude_repo_guidebook.pdf`

This includes:

- repository guide
- usage instructions with some examples
