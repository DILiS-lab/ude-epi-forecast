# UDE Epidemiology Repository Audit

> Audit of the `ude-epidemiology` repository as of 2026-06-27.

---

## Phase 1 — Map

### Directory Structure

```
ude-epidemiology/
├── run_forecast.py            ← Primary entry point (Hydra @main)
├── run_sweep.py               ← Multirun + auto-aggregate wrapper
│
├── configs/                   ← Hydra configuration tree
│   ├── config.yaml            ← Root: delegates to preset
│   ├── presets/               ← 9 end-to-end preset files
│   ├── architecture/          ← Model architectures (7 variants incl. transforms)
│   ├── priors/                ← Compartment model configs (14 priors)
│   ├── training/              ← Optimizer / strategy configs
│   ├── data/                  ← Dataset configs
│   ├── experiments/           ← Experiment-mode configs (forecast, frac_holdout)
│   ├── solvers/               ← ODE solver configs (tsit5)
│   └── launchers/             ← local (sequential) / local_parallel / slurm
│
├── src/
│   ├── models/                ← Neural DE classes
│   │   ├── base_ode.py        ← BaseODE(eqx.Module) — shared ODE infrastructure
│   │   ├── ude.py             ← UDE — flow/deriv UDE with prior + NN correction
│   │   ├── mlp.py             ← MlpNode — pure-MLP NODE baseline
│   │   └── model_utils/
│   │       ├── nn_utils.py            ← make_nn_input, scale_final_layer_weights
│   │       ├── prediction_maps.py     ← PredictionMap subclasses
│   │       ├── initial_conditions.py  ← z0 initialisers
│   │       ├── z0_constraints.py      ← z0 constraint factories
│   │       ├── model_transform.py     ← Log/identity latent transforms
│   │       └── model_diagnostics.py   ← node/ude diagnostics, nn_input_sensitivity
│   │
│   ├── priors/                ← Epidemiological compartment ODE priors
│   │   ├── base_compartment_model.py   ← CompartmentModelBase (eqx.Module)
│   │   ├── kinetic_params.py          ← BoundedConstant, GeneralizedLogistic, AsymmetricGaussian, DoubleLogistic, …
│   │   └── sir.py  seir.py  seird.py  seirs.py  seis.py  seiar.py  si.py  siar.py  sird.py  sirs.py  sis.py  sepiar.py
│   │
│   ├── training/
│   │   ├── train_orchestrator.py   ← Builds components, calls runner
│   │   ├── train_runner.py         ← Stage/epoch loop
│   │   ├── train_step.py           ← @eqx.filter_jit gradient step
│   │   ├── loss_functions.py       ← 9 loss fns + CombinedLoss
│   │   ├── training_strategies.py  ← Strategy callables
│   │   └── training_utils.py       ← Diagnostics, save_model, helpers
│   │
│   ├── data/
│   │   ├── data_loader.py          ← run_preprocessing(), load_dataset() convenience fns
│   │   ├── preprocess.py           ← load_preprocess (CSV → RawTimeSeries + dates)
│   │   ├── experiment_setup.py     ← build_exp_data (split + scale)
│   │   ├── data_structures.py      ← RawTimeSeries, SeriesData, ExpData, SplittingStruct
│   │   ├── data_scalings.py        ← MaxScaler, StandardScaler, IdentityScaler, …
│   │   └── __init__.py             ← Public API
│   │
│   └── utils/
│       ├── run_logging.py          ← W&B + MLflow init, epoch callbacks
│       ├── post_run_analysis.py    ← build_run_analysis (metrics + diagnostics)
│       ├── plotting.py             ← plot_master_panel
│       ├── printing_reporting.py   ← Console diagnostics, parameter counts
│       ├── save_run.py             ← save_run (.npz)
│       ├── load_run.py             ← load_hydra_run, load_aggregated, list_multirun_trajectory_counts
│       ├── hydra_aggregator.py     ← aggregate_multirun, horizon_aggregator
│       └── plotting_aggregate.py   ← Ensemble plots across sweep runs
│
├── tests/
│   ├── test_full_pipeline.py       ← Integration smoke tests (subprocess)
│   ├── test_kinetic_params.py      ← Unit: kinetic parameter classes
│   ├── test_training.py            ← Unit: loss functions
│   ├── test_prior_common.py        ← Unit: prior derivs interface (SIR)
│   ├── test_sir.py                 ← Unit: SIR prior
│   ├── test_scalers.py             ← Unit: scaler roundtrip
│   ├── test_aggregation.py         ← Unit: aggregator helpers
│   └── test_rhs_finiteness.py      ← Unit: prior rhs finiteness (SIR, SEIR)
│
├── scripts/
│   └── gen_synth_from_prior.py     ← Generate synthetic data from a prior
│
├── notebooks/
│   ├── introduction_to_framework.ipynb
│   └── ude_analysis.ipynb
│
└── data/
    ├── covid/                      ← COVID-19 case data
    ├── synthetic_seir/             ← Synthetic SEIR trajectories
    └── simbaml_synthetic/          ← SimbaML synthetic data
```

### Launcher Summary

| Launcher           | Hydra backend          | MLflow             | When to use                              |
| ------------------ | ---------------------- | ------------------ | ---------------------------------------- |
| `local`          | `basic` (sequential) | enabled            | Single runs (`basic_run`, `testing`) |
| `local_parallel` | `joblib` (n_jobs=4)  | **disabled** | Local sweeps / multiruns                 |
| `slurm`          | SLURM submitit         | **disabled** | Cluster jobs                             |

MLflow + SQLite deadlocks under concurrent writes; disabling it at the launcher level is the structural fix.

### Entry Points

| File                | Role                                                                              |
| ------------------- | --------------------------------------------------------------------------------- |
| `run_forecast.py` | Single or multi-run experiments via`@hydra.main`                                |
| `run_sweep.py`    | Wraps`run_forecast.py` as a subprocess then auto-aggregates the multirun output |

### Major Modules

| Module            | Responsibility                                                                         |
| ----------------- | -------------------------------------------------------------------------------------- |
| `src/models/`   | Neural DE classes —`BaseODE`, `UDE`, `MlpNode`                                  |
| `src/priors/`   | 12 epidemiological compartment ODE priors (SI → SEPIAR) + kinetic parameter classes   |
| `src/training/` | Orchestrator → runner → JIT step → strategies → loss functions                     |
| `src/data/`     | Two-layer pipeline: load/clean → split/scale; outputs`ExpData`                      |
| `src/utils/`    | W&B/MLflow logging, matplotlib plotting,`.npz` saving, sweep aggregation             |
| `configs/`      | Hydra config tree; presets compose architecture + prior + data + training + experiment |

---

## Phase 2 — Dependency Map & Execution Flow

### Static Import Graph

```
run_forecast.py
├── src.data
│   ├── preprocess          (load_preprocess → RawTimeSeries + dates)
│   ├── experiment_setup    (build_exp_data → ExpData)
│   │   └── data_scalings   (scaler_factory)
│   └── data_structures     (SeriesData, ExpData, RawTimeSeries, …)
│
├── src.training
│   ├── train_orchestrator
│   │   ├── train_runner
│   │   │   ├── train_step          (@eqx.filter_jit — JIT BOUNDARY)
│   │   │   │   └── loss_functions  (mse_loss, CombinedLoss, …)
│   │   │   ├── training_strategies (standard, curriculum, …)
│   │   │   └── training_utils      (calc_diagnostics, append_to_store)
│   │   │       └── model_diagnostics (compute_diags dispatch)
│   │   └── loss_functions          (loss_factory)
│   └── training_utils              (save_model)
│
├── src.models  (constructed via hydra.utils.instantiate)
│   ├── base_ode.BaseODE        (solver, z0, transform, concrete solve/prediction)
│   │   ├── ude.UDE             (prior + NN correction, flow or deriv level)
│   │   │   ├── model_utils.nn_utils.make_nn_input
│   │   │   └── priors.*        (hydra-instantiated)
│   │   │       └── base_compartment_model.CompartmentModelBase
│   │   │           └── priors.kinetic_params
│   │   └── mlp.MlpNode         (pure-MLP NODE baseline)
│   └── model_utils/
│       ├── nn_utils            (make_nn_input, scale_final_layer_weights)
│       ├── z0_constraints      (factory → constraint callables)
│       ├── model_transform     (log encode/decode)
│       └── prediction_maps     (PredictionMap subclasses)
│
└── src.utils
    ├── run_logging    (W&B + MLflow)
    ├── post_run_analysis
    ├── plotting
    ├── printing_reporting
    └── save_run
```

### Model Class Hierarchy

```
eqx.Module
└── BaseODE             Shared ODE infrastructure: solver, step_control, dt0, max_steps,
    │                   predictor, t_scale, N, target_scaler, constraints_fn, autonomous.
    │                   z0_free (trainable leaf), transform (static field), concrete z0
    │                   property (constraints → optional encode), concrete solve() via
    │                   ODETerm(vector_field), concrete prediction() with optional
    │                   transform decode. vector_field is abstract.
    │
    ├── UDE             Prior ODE + NN correction (flow or deriv level).
    │                   interaction_type: "perturbative"  f*(1+α·m_θ)
    │                                     "gating"        f*m_θ
    │                                     "additive"      f + α·m_θ
    │                                     "replacement"   m_θ
    │                   interaction_level: "flow" | "deriv"
    │
    └── MlpNode         Pure-MLP NODE baseline.
```

---

### Hydra Config Composition

```
python run_forecast.py [overrides]
         │
         ▼
  configs/config.yaml
  ┌──────────────────────────────────────┐
  │  defaults:                           │
  │    - presets: basic_run  ──────────┐ │
  │    - _self_              (wins)    │ │
  └──────────────────────────────────────┘
                                        │
                         configs/presets/basic_run.yaml
                         ┌────────────────────────────────────────┐
                         │ defaults:                              │
                         │   - /architecture: ude_flow           │
                         │   - /priors:       seir               │
                         │   - /data:         covid_counts_max   │
                         │   - /experiments:  forecast           │
                         │   - /solvers:      tsit5              │
                         │   - /training:     standard           │
                         │   - /launchers:    local              │
                         └────────────────────────────────────────┘
                                │
                                ▼ composed config keys:
                         cfg.models   cfg.priors   cfg.data
                         cfg.training cfg.experiments
                         cfg.solvers  cfg.launchers
```

Key Hydra instantiation points:

| Location                  | What is instantiated                                                               |
| ------------------------- | ---------------------------------------------------------------------------------- |
| `run_forecast.py`       | `cfg.architecture.model` → model class (partial, then called with runtime args) |
| `train_orchestrator.py` | `cfg.training.loss` → loss function or `CombinedLoss`                         |
| `train_orchestrator.py` | `cfg.training.optimizer` → `optax.adam(...)`                                  |
| `train_orchestrator.py` | `cfg.training.strategy` → strategy callable (partial)                           |
| `ude.py`                | `prior_cfg` → `PriorSeir` or other compartment model                          |
| `base_ode.py`           | `integration.solver` → `dfx.Tsit5()`                                          |
| `base_ode.py`           | `integration.stepsize_controller` → `dfx.PIDController`                       |

### Runtime Execution Flow

```
main()  [hydra.main]
  │
  ├── Tee(stdout → run.log)
  └── run_experiment(cfg)
        │
        ├── 1. LOGGING INIT
        │      log.init_wandb(cfg) → wandb.run
        │      log.init_mlflow(cfg) → mlflow.start_run()
        │      log_callback = fan-out to both
        │
        ├── 2. DATA PIPELINE
        │      load_preprocess(cfg.data)
        │        → CSV → clean → subset → RawTimeSeries + dates
        │      build_exp_data(cfg, raw, metadata)
        │        → time scaling (train_end / max)
        │        → target scaling (MaxScaler.fit on train y)
        │        → train_mask / forecast_mask
        │        → ExpData {training, forecast, full_window, …}
        │
        ├── 3. MODEL CONSTRUCTION
        │      instantiate(cfg.architecture.model, _partial_=True)(
        │          key, model_input, t_scale, target_scaler, N_model)
        │        → UDE.__init__
        │            ├── BaseODE.__init__ (solver, z0, predictor, transform)
        │            ├── hydra.instantiate(prior_cfg) → PriorSeir
        │            │     └── instantiate_kinetic for each β, γ, σ
        │            └── nn_raw = tuple(MLP instances)
        │                 └── scale_final_layer_weights(nn, 1e-4)
        │
        ├── 4. TRAINING
        │      train_orchestrator(cfg, model_input, model, log_callback)
        │        ├── loss_fn  = loss_factory("mse") or instantiate(CombinedLoss)
        │        ├── optimizer = optax.adam(exponential_decay)
        │        ├── opt_state = optimizer.init(filter(model, is_array))
        │        ├── strategy_fn = standard | plateau_growth | …
        │        └── training_runner(…)
        │              ├── Stage loop [curriculum: n_stage_cap ∈ [start_n…total]]
        │              │     optimizer.init() ← reset per stage
        │              │     └── Epoch loop [0 … num_epochs]
        │              │           strategy_fn(state) → instructions
        │              │           slice_window(model_input, 0:n_train_epoch)
        │              │           ┌─JIT─────────────────────────────────┐
        │              │           │ train_step(model, opt_state, …)     │
        │              │           │  filter_value_and_grad(loss_fn)     │
        │              │           │  freeze grads if freeze list set     │
        │              │           │  optimizer.update → apply_updates   │
        │              │           └─────────────────────────────────────┘
        │              │           compute_metrics(epoch, loss, model)
        │              │           append_to_store(metrics, history)
        │              │           [every diag_every] calc_diagnostics()
        │              │           [log_callback(metrics, step=epoch)]
        │              │           [early stopping check]
        │              └── return model, history
        │
        ├── 5. POST-TRAINING
        │      save_model (optional, cfg.experiments.save_model)
        │      build_run_analysis(cfg, exp_data, model)
        │        ├── model.solve(full_window) → sol
        │        ├── model.prediction(sol.ts, sol.ys) → preds (inv-scaled)
        │        ├── scaler_performance (MSE/MAE/RMSE train + forecast)
        │        ├── peak_detection (timing and magnitude)
        │        └── model diagnostics (vector field norms, simplex violations)
        │
        ├── 6. OUTPUT
        │      plot_master_panel(…) → plots/master_panel_*.png
        │      log_run_wandb(wandb_store, plots_dir)
        │      log_run_mlflow(wandb_store, plots_dir)
        │      save_run(cfg, history, analysis) → *.npz
        │
        └── return history, analysis
```

### Model Forward Pass — UDE

```
model(model_input=...) → __call__  [@eqx.filter_jit]
  │
  ├── solve(model_input)
  │     dfx.diffeqsolve(
  │       ODETerm(self.vector_field),  solver=Tsit5,
  │       t0, t1, dt0, y0=z0, saveat=ts,
  │       stepsize_controller=PIDController,
  │       adjoint=DirectAdjoint)
  │       │
  │       └── vector_field(t, z)  [called at every internal solver step]
  │               transform.decode(z) → z_phys  [if log transform active]
  │               └── physical_rhs(t, z_phys)
  │                     x = make_nn_input(t, z, autonomous, nn_input_mode)
  │                       autonomous=True  → z
  │                       "time"           → [t]
  │                       "full_state"     → [t, z]
  │                       "subset"         → [t, z[state_indices]]
  │                     nn_outs = tuple(nn_i(x) for nn_i in nn_raw)
  │                     ┌── if interaction_level == "flow":
  │                     │     flows = prior.base_flows(t, z)
  │                     │       → (β(t)/N·S·I,  σ(t)·E,  γ(t)·I)
  │                     │     mod = interaction(flows, nn_outs, alpha, idx)
  │                     │       perturbative: flow[i] * (1 + α_i · nn_i)
  │                     │       gating:       flow[i] * nn_i
  │                     │       additive:     flow[i] + α_i · nn_i
  │                     │       replacement:  flow[i] = nn_i
  │                     │     assembled = prior.derivs(t, z, *mod) → dz/dt
  │                     └── elif interaction_level == "deriv":
  │                           dzdt = prior.rhs(t, z)
  │                           dzdt.at[idx].add / mul / set nn contribution
  │                     return t_scale * assembled
  │
  └── prediction(ts, zs)
        transform.decode(zs) → zs_phys  [if transform active]
        predictor(ts, zs_phys, model) →
          PredictionPriorBaseFlow         → prior.base_flows[:, flow_index] * t_scale
          PredictStateIndex               → zs[:, idx]
          PredictionReadout               → softplus(readout_mlp(zs))
          HeteroscedasticFlowPrediction   → (physics mean, MLP log_var) tuple
          HeteroscedasticReadout          → (learned mean, learned log_var) tuple
```

---

## Phase 3 — Issues Found

### Bugs

*(No known bugs as of 2026-06-27)*

---

### Architectural Issues

**A2 — Circular import resolved by lazy local import** *(open)*
`src/models/model_utils/model_diagnostics.py`

```python
def compute_diags(model, ...):
    from src.models.ude import UDE  # deferred to break cycle
```

The cycle is: `ude` → `training_utils` → `model_diagnostics` → `ude`. The lazy import is a working workaround but is a symptom that `model_diagnostics` has too much knowledge of concrete model classes.

**A4 — Population `N` is coupled into the data layer** *(open)*
`src/data/experiment_setup.py`

`N_model` is derived inside `build_exp_data` from the target scaler and observation space config, then passed all the way to model constructors. The consequence: changing the scaling choice changes the value of `N` that the prior ODE sees. See TODO T1 for the planned fix.

---

### Dead Code

*(None identified as of 2026-06-27)*

---

### Missing Tests

| Area                                                                                     | Status                                                                                     |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Kinetic parameters (`FixedConstant`, `BoundedConstant`, `GeneralizedLogistic`, …) | **Partial** — 31 tests; `AsymmetricGaussian` + `DoubleLogistic` not yet covered |
| `UDE` forward pass                                                                     | Open                                                                                       |
| Prediction maps                                                                          | Open                                                                                       |
| Training strategies (`curriculum`, `two_stage_freeze`)                               | Open                                                                                       |
| Prior coverage — SEIR in`test_prior_common.py`                                        | Open (commented out)                                                                       |
| Data pipeline (`load_preprocess`, `build_exp_data`)                                  | Open                                                                                       |
| `z0_constraints` / `initial_conditions`                                              | Open                                                                                       |

---

### Performance Bottlenecks

**P4 — `compute_metrics` evaluates `model.z0` every epoch** *(open)*
`src/utils/run_logging.py`

`get_initial_latent_state(model)` calls `model.z0` at every epoch inside the hot training loop. For `BaseODE`, `z0` applies softmax/softplus constraints — cheap but still an unnecessary call on epochs where it isn't logged.

---

## Phase 4 — Prioritized Action List

### High — architectural debt

| #  | Issue                                                         | Location                 | Status                 |
| -- | ------------------------------------------------------------- | ------------------------ | ---------------------- |
| H2 | Circular import via lazy local`import` in `compute_diags` | `model_diagnostics.py` | Open                   |
| H4 | Population`N` coupling in data layer                        | `experiment_setup.py`  | Planned — see TODO T1 |

---

### Medium — test coverage gaps

| #  | Gap                                                             | Status                                                                                                             |
| -- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| M1 | `UDE` forward pass — no unit test                            | Open                                                                                                               |
| M2 | Kinetic parameter classes                                       | **Partial** — `test_kinetic_params.py` covers 6 classes; `AsymmetricGaussian` + `DoubleLogistic` open |
| M3 | Training strategies (`curriculum`, `two_stage_freeze`)      | Open                                                                                                               |
| M4 | Prior coverage in`test_prior_common.py` — SEIR commented out | Open                                                                                                               |
| M6 | `z0_constraints` and `initial_conditions` — no tests       | Open                                                                                                               |

---

### Medium — performance

| #  | Issue                                              | Location           | Status |
| -- | -------------------------------------------------- | ------------------ | ------ |
| P4 | `compute_metrics` calls `model.z0` every epoch | `run_logging.py` | Open   |

---

---

## Planned Refactors (TODO)

### T1 — Move N to the prior; decouple from data layer

**Motivation:**
`N` (population size) is only meaningful for compartment models (SIR, SEIR, …). Currently it flows through the entire stack — data config → `experiment_setup.py` → `ExpData.N_scaled` → `run_forecast.py` → `BaseDiffEq.__init__` — even for models that don't need it. It is also coupled to the MaxScaler: `N_scaled = target_scaler.transform(population)`, meaning changing the scaler silently changes the value of N seen by the ODE.

**Target design:**

- N is a parameter of the **prior**, not the infrastructure
- Compartment prior configs carry `N: ${data.population}` (Hydra interpolation)
- `BaseODE.self.N` removed; `ExpData.N_scaled` removed; `experiment_setup.py` stops touching N entirely

**Prerequisite — transform architecture:**
For the prior to use raw `N` correctly, `physical_rhs` must always receive **physical (decoded) states**, not scaled states. This already holds when `self.transform` is set — `UDE.vector_field` calls `transform.decode(z)` before `physical_rhs`. The gap is the `transform is None` path, where z is passed through as-is. The fix is to default to `IdentityTransform()` instead of `None` — it already exists in `model_transform.py` and its `decode` is a no-op, so the `transform is None` branches disappear and `physical_rhs` always receives decoded states.

**Concrete steps:**

1. Add `N: ${data.population}` to each compartment prior config (`seir.yaml`, `sir.yaml`, `seird.yaml`, etc.)
2. Verify each `CompartmentModelBase` subclass reads `self.N` from its own Hydra-instantiated config (most already do)
3. Remove `N_model` / `N_scaled` from `experiment_setup.py`
4. Remove `N_scaled` field from `ExpData` (`data_structures.py`)
5. Remove `N_model` argument from `run_forecast.py` model construction call
6. Remove `N` parameter from `BaseODE.__init__` and `self.N`
7. Audit any remaining references to `self.N` outside of prior classes
8. Default `transform` to `IdentityTransform()` instead of `None`; remove all `if self.transform is None` branches in `base_ode.py`, `ude.py`, and `model_diagnostics.py`

**Separation of concerns after refactor:**

| Concern                                | Owner                     |
| -------------------------------------- | ------------------------- |
| Coordinate change (latent ↔ physical) | `model_transform`       |
| Physics, N, β, γ…                   | Prior                     |
| Numerical range of training data       | Transform / data pipeline |

---

## Reproducibility Notes

The system is generally well-designed for reproducibility:

1. Hydra captures the full composed config into `hydra_config/` per run output directory
2. `seed` flows from config through to `jax.random.PRNGKey` at the top of `run_experiment`
3. W&B logs the complete flat config dict; MLflow logs as params
4. `.npz` local saves include the full training history and all analysis arrays
5. Model weights can be serialised via `eqx.tree_serialise_leaves` (gated by `cfg.experiments.save_model`)

**Gap**: there is no pinned environment alongside the SLURM configs. `uv.lock` covers local `.venv` runs; cluster jobs use `node_20_3.yml` (conda) which has no equivalent lock file. Cluster and local environments can diverge silently.

---

## Differences from neural_ode

The following were removed during contraction to scope the repository to the epidemiology paper (UDE track only):

**Models removed**

- `src/models/ncde.py` — `NcdeNode` (Neural CDE encoder model)
- `src/models/ncde_ude.py` — `NcdeUde` (NCDE + prior hybrid)
- `src/models/nsde.py` — `NeuralStochasticEq` (SDE)

**Priors removed**

- `src/priors/lotka_volterra.py`
- `src/priors/sirv.py`
- `src/priors/sirvd.py`
- `src/priors/tumor_immune.py`
- `src/priors/brownian_diffusion.py`
- `src/priors/neural_drift.py`
- `src/priors/zero_diffusion.py`
- `src/priors/zero_drift.py`

**Configs removed**

- `configs/architecture/ncde_node.yaml`, `ncde_ude.yaml`, `nsde.yaml`, `ude_flow_state_uq.yaml`
- `configs/priors/seir_beta_logistic.yaml`, `seir_beta_mlp.yaml`, `seir_bounded.yaml`, `seir_fixed_constant.yaml`, `sirv.yaml`
- `configs/presets/mlp_ude_seed_scan.yaml`, `pure_seed_scan.yaml`, `training_scan.yaml`

**Notebooks & scripts removed**

- `notebooks/kinetic_parameters_seeds.ipynb`, `model_misspecification.ipynb`, `sweep_analysis.ipynb`
