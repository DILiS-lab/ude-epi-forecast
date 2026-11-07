<div align="center">

# Neural Differential Equation Framework for Time-Series Modelling

[![tests](https://github.com/DILiS-lab/ude-epi-forecast/actions/workflows/tests.yaml/badge.svg?branch=main)](https://github.com/DILiS-lab/ude-epi-forecast/actions/workflows/tests.yaml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![JAX](https://img.shields.io/badge/-JAX-orange)
![Equinox](https://img.shields.io/badge/-Equinox-purple)
![Diffrax](https://img.shields.io/badge/-Diffrax-purple)
![Hydra](https://img.shields.io/badge/-Hydra-lightblue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

📖 [Guidebook](documents/ude_repo_guidebook.pdf) | ⚙️ [Configs](configs/README.md) | 🧠 [Models](src/models/README.md)

</div>

This project implements a modular framework for neural differential equations and universal differential equations with a focus on time series forecasting in epidemiology.

Mechanistic priors included: SI, SIS, SIR, SIRS, SEIS, SEIR, SEIRS, SIAR, SEIAR, SEPIAR.

The core design separates:

- configuration
- mechanistic priors
- neural components
- data preprocessing
- model construction
- training
- logging,
- analysis,
- reporting.

 This enables flexible combinations of informed and purely data-driven models.


## Dependencies

The framework is built on the following core libraries:

- [JAX](https://jax.readthedocs.io/) — array computing and automatic differentiation
- [Equinox](https://docs.kidger.site/equinox/) — lightweight neural network library for JAX
- [Diffrax](https://docs.kidger.site/diffrax/) — numerical solvers for differential equations
- [Optax](https://optax.readthedocs.io/) — gradient-based optimisation
- [jaxtyping](https://docs.kidger.site/jaxtyping/) — array shape annotations
- [Hydra](https://hydra.cc/) — composable configuration system, with the joblib and submitit launchers for parallel runs locally and on Slurm
- [Pandas](https://pandas.pydata.org/) — data manipulation
- [Matplotlib](https://matplotlib.org/) and [Plotly](https://plotly.com/python/) — plotting
- [Weights &amp; Biases (W\&B)](https://wandb.ai/) and [MLflow](https://mlflow.org/) — experiment tracking and logging

---

## Mathematical formulation

Our repository is focused on universal differential equations, which combine neural differential equations and mechanistic ordinary differential equations.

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
\frac{dz}{dt} = F_{\text{prior}}(t, z) + F_\theta(t, z)
$$

**Multiplicative process correcting UDE**

$$
f^{(i)}_{\text{mod}} = f^{(i)}_{\text{prior}} \cdot m_{\theta,i}(t, z)
$$

The corrected processes are assembled into the derivative as

$$
\frac{dz}{dt} = B  f_{\text{mod}}(t, z),
$$

where $B$ maps each process to the compartments it moves people between.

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
uv run python main.py
```

This runs the default configuration.

With hydra we can easily overwrite parameters without having to make new configurationf files

## Hydra

```bash
uv run python main.py training.num_epochs=200
```

You can all override several configs at once

```bash
uv run python main.py presets=basic_run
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

### Multiruns

A preset with a sweeper block runs several jobs, e.g. one per UDE construction:

```bash
uv run python main.py presets=smoke_ude_interactions
```

When the last job finishes, the sweep is aggregated automatically into
`multirun/<date>/<time>/aggregate_<preset>_<data>_<date>/`: `sweep_summary.csv` (one row per
completed run), `sweep_status.csv` (every run, failed ones included), `arrays.npz`, comparison
plots and `sweep.log`. To aggregate again by hand (e.g. after a Slurm timeout):

```bash
uv run python -m src.utils.hydra_aggregator multirun/<date>/<time>
```

> Note: The `outputs/` directory is not tracked by Git and is intended for local experiment results only.

## Experiment tracking with Weights & Biases and MLflow

The project supports optional experiment tracking via [W&amp;B](https://wandb.ai/) as well as [MLflow](https://mlflow.org/). Logging to either is controlled in the experiment config file.

MLflow needs no account: runs are stored locally in `mlflow.db`, and `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` opens them in the browser.

### Setup

1. Log in (one-time):
   ```bash
   wandb login
   ```

## Repository Structure

```
├── configs/                      # Hydra configuration files (config.yaml is the root)
│   ├── architecture/             # Model architectures: UDE constructions, pure prior, MLP
│   ├── data/                     # Datasets and their scaling
│   ├── experiments/              # Train / forecast split settings
│   ├── launchers/                # Where runs execute (local, Slurm)
│   ├── priors/                   # Compartment priors (SIR, SEIR, ...)
│   ├── presets/                  # Full experiment setups (basic_run, sweeps, ...)
│   ├── scripts/                  # Configs for standalone scripts
│   ├── solvers/                  # ODE solver settings
│   └── training/                 # Training strategies and optimiser
├── data/                         # Datasets
├── src/                          # Core source code
│   ├── data/                     # Data loading, preprocessing, and scaling
│   ├── models/                   # Model classes (UDE, pure MLP) and their utilities
│   ├── priors/                   # Compartment prior classes and kinetic parameters
│   ├── training/                 # Training orchestrator, runner, loss functions, strategies
│   └── utils/                    # Plotting, logging, saving, post-run analysis,
│                                  #   and aggregation of local Hydra multirun outputs
├── wandb_sweeps/                 # W&B sweep config files and result aggregator
├── notebooks/                    # Jupyter notebooks for analysis
├── documents/                    # PDF guide and LaTeX source
├── tests/                        # Pytest unit tests
├── outputs/                      # Single-run outputs (auto-generated by Hydra, not tracked)
├── multirun/                     # Multirun sweep outputs (auto-generated by Hydra, not tracked)
├── main.py               # Main entry point
└── pyproject.toml                # Project dependencies
```

## Documentation

A detailed repository guide is available in:

- `documents/ude_repo_guidebook.pdf`

This includes:

- usage instructions with some examples

## ✨ Contributors

<table>
  <tr>
    <td align="center"><a href="https://github.com/Miaza235"><img src="https://github.com/Miaza235.png" width="100px;" alt="Miaza235"/><br /><sub><b>Mia Conlon</b></sub></a><br />💻 📖</td>
    <td align="center"><a href="https://github.com/umurcankaya"><img src="https://github.com/umurcankaya.png" width="100px;" alt="umurcankaya"/><br /><sub><b>Umur Can Kaya</b></sub></a><br />💻</td>
    <td align="center"><a href="https://github.com/swewagner"><img src="https://github.com/swewagner.png" width="100px;" alt="swewagner"/><br /><sub><b>Swenja Wagner</b></sub></a><br />💻 📖</td>
  </tr>
</table>

💻 code · 📖 documentation
