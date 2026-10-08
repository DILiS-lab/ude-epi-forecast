# UDE Epidemiology Repository Audit

> Audit of the `ude-epidemiology` repository as of 2026-07-01. The code map (Phase 1) was updated
> on 2026-10-08 for the named UDE constructions; findings keep their original dates.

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
│   ├── architecture/          ← Model architectures (7 variants + 2 transforms)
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
│   │   ├── base_compartment_model.py   ← CompartmentModelBase (eqx.Module); instantiate_kinetic,
│   │   │                                  require_kinetic_models shared across all subclasses
│   │   ├── kinetic_params.py          ← single KineticParameter class (fixed or trainable within
│   │   │                                  bounds, selected by a `trainable` flag, not by class choice)
│   │   └── si.py  sir.py  sis.py  seis.py  sirs.py  seirs.py  siar.py  seiar.py  seir.py  sepiar.py
│   │       (every kinetic parameter on every prior is a bare-named field, e.g. `beta`, config-swappable via kinetic_params.py)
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
│   │   ├── preprocess.py           ← load_preprocess (CSV → RawTimeSeries)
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
│   ├── test_rhs_finiteness.py      ← Unit: prior rhs finiteness (SIR, SEIR)
│   ├── test_ude_parameter_level.py ← Unit: UDE "parameter" level (round-trip, hand-computed
│   │                                   corrections, gradient flow, both parameter constructions)
│   ├── test_ude_constructions.py   ← Unit: named constructions (names, links, bounds, recovery at u=0)
│   └── test_ude_correction_storage.py ← Unit: base_values_traj + correction_traj reproduce the vector field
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
| `src/priors/`   | 10 epidemiological compartment ODE priors (SI → SEPIAR) + kinetic parameter classes   |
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
│   ├── preprocess          (load_preprocess → RawTimeSeries)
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
│   │   │   └── training_utils      (append_to_store)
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
    ├── UDE             Prior ODE + NN correction, configured by a named construction
    │                   (ude_consistency.CONSTRUCTIONS); u = raw NN output, no final activation:
    │                     process_perturbative    f·(1+α·expm1(u))
    │                     process_replacement     softplus(u)
    │                     parameter_perturbative  L(L⁻¹(p)+α·u), logit link onto (lower, upper)
    │                     parameter_additive      L(L⁻¹(p)+α·u), two-sided softplus onto (lower, upper)
    │                     derivative_additive     dz/dt + α·u
    │                   interaction_level: "process" — corrects prior processes before assembly
    │                                     "deriv" — corrects assembled dz/dt directly
    │                                     "parameter" — corrects a kinetic rate (e.g. beta)
    │                                       before it feeds the flow equations
    │                   All three levels share one `interaction()` method (obj cast to a
    │                   jax array, corrected via .at[idx] functional updates) — the only
    │                   per-level difference is what obj represents and how the corrected
    │                   result gets used afterward.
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
                         │   - /architecture: process_perturbative│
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
        │        → CSV → clean → window → RawTimeSeries
        │      build_exp_data(cfg, raw)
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
        │            ├── nn_raw = tuple(MLP instances)
        │            └── links = one (link, link_inv) per corrected index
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
        │              │           │  if freeze: zero grads subtree      │
        │              │           │  optimizer.update                   │
        │              │           │  if freeze: zero updates subtree    │
        │              │           │  apply_updates                      │
        │              │           └─────────────────────────────────────┘
        │              │           compute_metrics(epoch, loss, model)
        │              │           append_to_store(metrics, history)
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
  │                     _nn_outputs(t, z):
  │                       x = make_nn_input(t, z, autonomous, nn_input_mode)
  │                         autonomous=True  → z
  │                         "time"           → [t]
  │                         "full_state"     → [t, z]
  │                         "subset"         → [t, z[state_indices]]
  │                       nn_outs = tuple(squeeze(nn_i(x)) for nn_i in nn_raw)
  │                     ┌── if interaction_level in ("process", "parameter"):
  │                     │     mod = modulated_processes(t, z)
  │                     │       "process":   obj = list(prior.base_flows(t, z))
  │                     │                    corrected = interaction(obj, nn_outs)
  │                     │                    return corrected                    (process values)
  │                     │       "parameter": names = prior.kinetic_parameter_names
  │                     │                    obj = [getattr(prior, n)() for n in names
  │                     │                           at active_idx]
  │                     │                    corrected = interaction(obj, nn_outs)
  │                     │                    return prior.base_flows(t, z, kinetic=tuple(corrected))
  │                     │     assembled = prior.rhs(t, z, *mod) → dz/dt
  │                     └── elif interaction_level == "deriv":
  │                           dzdt = prior.derivs(t, z)
  │                           assembled = interaction(dzdt, nn_outs)
  │                     interaction(obj, nn):  [shared by all 3 levels]
  │                       output = jnp.asarray(obj)
  │                       for idx, u, alpha_i, (L, L_inv) in zip(active_idx, nn, active_alpha, links):
  │                         parameter or additive: output.at[idx].set(L(L_inv(obj) + alpha_i·u))
  │                         perturbative:          output.at[idx].mul(1 + alpha_i·L(u))
  │                         replacement:           output.at[idx].set(L(u))
  │                     return t_scale * assembled
  │
  ├── evaluate_correction(ts, zs)     → the correction actually applied, corrected − base,
  │                                      through interaction(); shape (T, n_active)
  ├── evaluate_base_values(ts, zs)    → same shape, the RAW/uncorrected value at each active
  │                                      index (beta() / base_flows(t,z)[idx] / derivs(t,z)[idx]
  │                                      depending on interaction_level) — pairs with evaluate_correction
  │                                      for plotting "correction vs. the thing being corrected"
  └── correction_labels               → human-readable name per active index (e.g. "beta",
                                         state name for deriv level, "process_i" for process level)
  │
  └── prediction(ts, zs)
        transform.decode(zs) → zs_phys  [if transform active]
        predictor(ts, zs_phys, model) →
          PredictState                    → zs[:, idx]
          PredictDerivSum                 → sum(dz[start:end])
          PredictReadout                  → softplus(readout_mlp(zs))
          PredictPriorFlow                → prior.base_flows[:, flow_index] * t_scale
                                            (uncorrected prior flow)
          PredictFlow                     → modulated_processes[:, flow_index]
                                            (NN-corrected flow)
          HeteroscedasticReadout          → (learned mean, learned log_var) tuple
          HeteroscedasticPriorFlow        → (uncorrected prior flow mean, log_var) tuple
          HeteroscedasticFlow             → (modulated flow mean, log_var) tuple
```

---

### Architectural Issues

**A2 — Unnecessary deferred import in `compute_diags`** *(resolved 2026-10-08: `compute_diags` was removed with the unused post-run diagnostics)*
`src/models/model_utils/model_diagnostics.py`

```python
def compute_diags(model, ...):
    from src.models.ude import UDE  # deferred to break cycle
```

There is no import cycle. `ude.py` imports nothing from `src.training`, so the first edge does not exist and the deferred import is unnecessary — `repo_cleaning` hoists it to module level and the package still imports cleanly in either order. What remains is not a cycle but a coupling: `model_diagnostics` has direct knowledge of concrete model classes.

---

### Missing Tests

**Total test suite: 109 tests across 10 files** (`tests/*.py`) — `test_aggregation.py` (5), `test_full_pipeline.py` (3, integration/subprocess), `test_kinetic_params.py` (20), `test_prior_common.py` (30), `test_rhs_finiteness.py` (9), `test_scalers.py` (1), `test_sir.py` (4), `test_training.py` (2), `test_ude_consistency.py` (5), `test_ude_parameter_level.py` (10).

| Area                                                                                     | Status                                                                                                                                |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Kinetic parameters (single `KineticParameter` class, fixed or trainable) | **Resolved** — 20 tests covering both regimes, the `lower>=upper` guard, and `random_init`; a further 5 tests in `test_ude_consistency.py` cover the trainable/NN-corrected identifiability guard |
| `UDE` forward pass                                                                     | **Resolved** — `test_ude_parameter_level.py` (round-trip, hand-computed corrections, gradient flow, all 4 interaction_types) |
| Prediction maps                                                                          | Open                                                                                                                                  |
| Training strategies (`curriculum`, `two_stage_freeze`)                               | Open                                                                                                                                  |
| Prior coverage in`test_prior_common.py`                                                | **Resolved** — all 10 priors covered (was SEIR-only, commented out)                                                            |
| Data pipeline (`load_preprocess`, `build_exp_data`)                                  | Open                                                                                                                                  |
| `z0_constraints` / `initial_conditions`                                              | Open                                                                                                                                  |

---

### Performance Bottlenecks

**P4 — `compute_metrics` evaluates `model.z0` every epoch** *(open)*
`src/utils/run_logging.py`

`get_initial_latent_state(model)` calls `model.z0` at every epoch inside the hot training loop. For `BaseODE`, `z0` applies softmax/softplus constraints — cheap but still an unnecessary call on epochs where it isn't logged.

---

## Phase 4 — Prioritized Action List

### High — architectural debt

| #  | Issue                                                         | Location                 | Status |
| -- | ------------------------------------------------------------- | ------------------------ | ------ |
| H2 | Unnecessary deferred`import` in `compute_diags` (no cycle exists) | `model_diagnostics.py` | Resolved (function removed) |

---

### Medium — test coverage gaps

| #  | Gap                                                        | Status                                                                                                                                                                                          |
| -- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| M1 | `UDE` forward pass — no unit test                       | **Resolved** — `test_ude_parameter_level.py`                                                                                                                                           |
| M2 | Kinetic parameter classes                                  | **Resolved** — `test_kinetic_params.py` covers all five concrete classes (`MLPKinetic`/`LockdownBeta` removed from the codebase, no longer a gap) |
| M3 | Training strategies (`curriculum`, `two_stage_freeze`) | Open                                                                                                                                                                                            |
| M4 | Prior coverage in`test_prior_common.py`                  | **Resolved** — all 10 priors covered                                                                                                                                                     |
| M6 | `z0_constraints` and `initial_conditions` — no tests  | Open                                                                                                                                                                                            |

---

### Medium — performance

| #  | Issue                                              | Location           | Status |
| -- | -------------------------------------------------- | ------------------ | ------ |
| P4 | `compute_metrics` calls `model.z0` every epoch | `run_logging.py` | Open   |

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

- `src/models/ncde`
- `src/models/ncde_ude`
- `src/models/nsde`

**Priors removed**

- `src/priors/lotka_volterra`
- `src/priors/sirv`
- `src/priors/sirvd`
- `src/priors/tumor_immune`
- `src/priors/brownian_diffusion`
- `src/priors/neural_drift`
- `src/priors/zero_diffusion`
- `src/priors/zero_drift`

**Configs removed**

- `configs/architecture/ncde_node`, `ncde_ude`, `nsde`, `ude_flow_state_uq`
- `configs/priors/seir_beta_logistic`, `seir_beta_mlp`, `seir_bounded`, `seir_fixed_constant`, `sirv`
- `configs/presets/mlp_ude_seed_scan`, `pure_seed_scan`, `training_scan`

**Notebooks & scripts removed**

- `notebooks/kinetic_parameters_seeds`, `model_misspecification`, `sweep_analysis`

**Runtime features removed** *(after the initial contraction, 2026-07-08)*

These still exist in neural_ode but were removed here, so neural_ode is now the only one of
the two repositories that has them:

- **Calendar-date time handling.** neural_ode's data pipeline can treat a dataset's time
  axis as calendar dates — `time.kind: "dates"`, a date-string column parsed with
  `pd.to_datetime` into days-since-first-date, date-string `window` / `train_start` /
  `train_end` bounds, and an `ExpData.dates` array with `dates_full` / `split_date`.
  ude-epidemiology is index-only: `time.kind` is gone, and time is either an integer
  `time_col` or the DataFrame row index (`time_col: null`).
- **Lightweight running mode.** neural_ode has an `experiments.lightweight` flag that, for
  large sweeps, skips post-run diagnostics, the stored trajectory / correction arrays,
  per-timestep W&B logging, and plot uploads. ude-epidemiology always runs full-fidelity;
  the flag was removed, and lean runs are instead managed via the existing `plotting.*` /
  `wandb.enabled` / `mlflow.enabled` switches (diagnostics during training were removed).
