# Neural ODE Project

JAX-based neural ODE / UDE framework for epidemiological modeling. Combines MLP neural networks with mechanistic compartmental priors (SIR, SEIR, SEIAR, etc.) to learn latent dynamics from time-series data.

## Build & Run

```bash
conda env create -f node_20_3.yml   # or: pip install -e .
python run_forecast.py               # main entry point (Hydra config from configs/config.yaml)
python run_forecast.py +presets=covid_test  # override preset
JAX_DISABLE_JIT=1 python run_forecast.py   # debug without JIT
```

No test suite exists yet. Validate models with `src.utils.printing_reporting.print_initial_diags()`.

## Architecture

```
run_forecast.py          # 10-step pipeline: load → preprocess → split → build model → train → analyze → save
src/
  data/                  # CSV loading, scaling (MaxScaler etc.), train/test splitting, curriculum slicing
  models/                # BaseNODE → MlpNode, StateCorrectionUDE (additive), FlowUDE (multiplicative), NCDE
    priors/              # MechanicalPriorBase → PriorSir, PriorSeir, PriorSeiar, PriorLotkaVolterra, etc.
    prediction_maps.py   # Observation mappings: PredictStateIndex, PredictInfectionIncidence, PredictCaseIncidence
  training/              # train_step (JIT), training_runner (epoch loop), strategies (standard/curriculum/two_stage)
    loss_functions.py    # mse_loss, mae_loss, rmse_loss, rel_rmse_loss — signature: loss_fn(model, model_input, args)
  utils/                 # plotting, save/load runs, W&B logging, post-run analysis
configs/                 # Hydra composable YAML — see configs/README.md
```

**Data flow:** CSV → `load_and_preprocess()` → `TimeSeriesData` + `DatasetMetaData` → `build_exp_data()` splits → model training → prediction in scaled space → analysis/plots → `save_run()` to `outputs/`.

## Code Conventions

- **JAX ecosystem only:** `jax.numpy` (never bare numpy in JIT paths), `equinox` modules, `diffrax` solvers, `optax` optimizers, `jaxtyping` annotations (`Float[Array, "dim"]`)
- **Positive parameters:** Store raw values, transform with `jax.nn.softplus` (not sigmoid) — e.g., `beta = softplus(beta_raw)`
- **Static fields:** Non-trainable config uses `eqx.field(static=True)` (solver, predictor, flags)
- **JIT:** Use `@eqx.filter_jit` (not `@jax.jit`) — it respects equinox PyTree filtering
- **Forward pass:** `predictions = model(model_input=model_input, args=args)` — integrates ODE then applies prediction map
- **Imports:** Absolute from `src.` (e.g., `from src.models.mlp import MlpNode`); avoid circular deps

## Model Patterns

All models inherit `BaseNODE` (in `src/models/node_classes.py`) which handles ODE integration via diffrax. Subclasses define `vector_field(t, z, args)`:

- **Pure Neural ODE** (`MlpNode`): `dy/dt = alpha_nn * NN(t, z)`
- **Additive UDE** (`StateCorrectionUDE`): `dy/dt = alpha_prior * prior(t, z) + alpha_nn * NN(t, z)`
- **Flow UDE** (`FlowUDE`): `dy/dt[i] = prior(t, z)[i] * m_theta_i(t, z)` (multiplicative)

Priors inherit `MechanicalPriorBase` and implement `base_flows()` + `derivs()`.

## Hydra Configuration

Configs compose via presets in `configs/presets/`. Each preset selects a model, data source, solver, training strategy, and experiment mode. Override any value from CLI:

```bash
python run_forecast.py +presets=ude_synth training.num_epochs=8000 models.mlp.depth=3
```

Key patterns in YAML: `_target_` for constructable objects, `_partial_: true` for partial application, `${ref}` for cross-config references. See `configs/README.md` for details.

## Further Documentation

- `README.md` — Mathematical formulation and framework overview
- `src/models/README.md` — Model design: BaseNODE, additive/flow architectures, priors
- `src/training/README.md` — Training strategies and loss functions
- `configs/README.md` — Configuration system and preset patterns
- `documents/node_guide.tex` — Academic guide (LaTeX)</content>
<parameter name="filePath">.github/copilot-instructions.md