# UDE Epidemiology Repository Audit

> Audit of the `ude-epidemiology` repository, first written 2026-07-01. Updated 2026-10-13 for
> model saving/loading, `run_info.json`, the config-resolver move, new tests, GitHub templates and
> the single `run.log`. Updated 2026-10-23 for the multistart initialisation (`ode_init` config
> group, samplers, `WriteOdeInitTable` callback, `build_ode_init` / `ode_start`), with a review of
> the parts that had drifted (config tree, `basic_run` defaults, where the model is built, the
> constructions module, the test list).
> Updated 2026-11-06 for automatic multirun aggregation (#91: run status,
> resource tracking, the aggregation callback, run and sweep summaries, comparison plots).

---

## Phase 1 — Map

### Directory Structure

```
ude-epidemiology/
├── main.py                    ← Primary entry point (Hydra @main) for single runs and multiruns;
│                                writes run.log, run_info.json (status, resources), run_summary.csv,
│                                model.eqx, checkpoint.eqx; fail_traceback.log if the run failed
│
├── configs/                   ← Hydra configuration tree
│   ├── config.yaml            ← Root: defaults nn, ode_init, preset
│   ├── nn/                    ← correction-network size (small, standard, large)
│   ├── presets/               ← 27 end-to-end preset files (lhs_sir_synthetic, lhs_seir_covid: multistarts)
│   ├── architecture/          ← Model architectures (12 variants)
│   ├── priors/                ← Compartment model configs (20 priors)
│   ├── ode_init/              ← ODE start: fixed_initial_value (default), multistart_random,
│   │                            multistart_latin_hyper_cube (one job per row; registers the callback)
│   ├── training/              ← Optimizer / strategy configs
│   ├── data/                  ← Dataset configs
│   ├── experiments/           ← Experiment-mode configs (forecast, frac_holdout)
│   ├── solvers/               ← ODE solver configs (tsit5)
│   ├── launchers/             ← local (sequential) / local_parallel / slurm
│   └── scripts/               ← configs for scripts/ (gen_prior.yaml)
│
├── src/
│   ├── models/                ← Neural DE classes
│   │   ├── abstract_model.py  ← AbstractModel(eqx.Module) — train / forecast / __call__, for every model
│   │   ├── base_ode.py        ← BaseODE(AbstractModel) — shared ODE infrastructure
│   │   ├── ude.py             ← UDE — flow/deriv UDE with prior + NN correction
│   │   ├── mlp.py             ← MlpNode — pure-MLP NODE baseline
│   │   ├── baselines/         ← models without an ODE (family: baseline)
│   │   │   ├── persistence.py ← Persistence — the last training value, flat
│   │   │   └── linear.py      ← Linear — persistence + ridge-fitted correction from the last n_lags values
│   │   ├── model_builder.py   ← build_model(cfg, exp_data, key); used by main and load_model
│   │   └── model_utils/
│   │       ├── nn_utils.py            ← make_nn_input, scale_final_layer_weights
│   │       ├── prediction_maps.py     ← PredictionMap subclasses
│   │       ├── initial_conditions.py  ← z0 initialisers
│   │       ├── z0_constraints.py      ← z0 constraint factories
│   │       ├── ude_consistency.py     ← named constructions (CONSTRUCTIONS), links (LINKS,
│   │       │                            PARAMETER_LINKS), identifiability guard
│   │       ├── probability_distributions.py ← start distributions (Uniform, LogUniform, LogNormal; from_unit)
│   │       ├── initialisation_samplers.py   ← multistart samplers (Latin hypercube, random) + sampled_parameters
│   │       ├── ode_init.py                  ← build_ode_init (a run's start), table of starts (csv + json)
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
│   │   ├── loss_functions.py       ← 9 loss fns, regularisers (l1, l2, deriv_nn), CombinedLoss,
│   │   │                              startup check (count losses need counts)
│   │   └── training_utils.py       ← Diagnostics, save_model, save_checkpoint (safe write), helpers
│   │
│   ├── data/
│   │   ├── data_loader.py          ← run_preprocessing(), load_dataset() convenience fns
│   │   ├── preprocess.py           ← load_preprocess (CSV → RawTimeSeries)
│   │   ├── experiment_setup.py     ← build_exp_data (split + scale)
│   │   ├── data_structures.py      ← RawTimeSeries, SeriesData (ts, y + solver grid grid_ts, obs_end), make_series_data, ExpData, SplittingStruct
│   │   ├── data_scalings.py        ← MaxScaler, StandardScaler, IdentityScaler, …
│   │   └── __init__.py             ← Public API
│   │
│   └── utils/
│       ├── run_logging.py          ← W&B + MLflow init, epoch callbacks
│       ├── post_run_analysis.py    ← build_run_analysis (metrics + diagnostics)
│       ├── plotting.py             ← plot_master_panel
│       ├── printing_reporting.py   ← Console diagnostics, parameter counts; sweep_values,
│       │                              multirun header and end box
│       ├── save_run.py             ← save_run (.npz), get_run_info, update_run_info (run_info.json)
│       ├── track_resources.py      ← resource_snapshot, calc_resources (wall/CPU time, peak memory)
│       ├── load_run.py             ← load_model(run_dir), load_hydra_run, load_aggregated,
│       │                              list_multirun_trajectory_counts
│       ├── config_resolvers.py     ← register_config_resolvers() (OmegaConf resolvers)
│       ├── hydra_callbacks.py      ← AutomatedMultirunAggregator (aggregates every multirun),
│       │                              WriteOdeInitTable (multistart start table)
│       ├── hydra_aggregator.py     ← aggregate_multirun, horizon_aggregator, write_run_summary;
│       │                              writes sweep_summary.csv, sweep_status.csv, sweep.log
│       └── plotting_aggregate.py   ← Ensemble plots; comparison plots per swept axis
│
├── tests/
│   ├── test_full_pipeline.py       ← Integration smoke tests (subprocess)
│   ├── test_load_model.py          ← Integration: train, save, load_model, same predictions
│   ├── test_prediction_map_units.py ← Unit: prediction maps with t_scale > 1
│   ├── test_persistence.py        ← Unit + integration: Persistence baseline
│   ├── test_linear.py             ← Unit + integration: Linear baseline (fit, rollout, no peeking at forecast days)
│   ├── test_z0_initialisation.py   ← Unit: z0 initialisation strategies
│   ├── test_ude_consistency.py     ← Unit: identifiability guard
│   ├── test_kinetic_params.py      ← Unit: kinetic parameter classes
│   ├── test_training.py            ← Unit: loss functions
│   ├── test_curriculum.py          ← Unit: curriculum training
│   ├── test_prior_common.py        ← Unit: prior derivs interface (SIR)
│   ├── test_sir.py                 ← Unit: SIR prior
│   ├── test_scalers.py             ← Unit: scaler roundtrip
│   ├── test_aggregation.py         ← Unit: aggregator helpers, sweep_values, comparison plots,
│   │                                   update_run_info, horizon_aggregator (fake run folders)
│   ├── test_rhs_finiteness.py      ← Unit: prior rhs finiteness (SIR, SEIR)
│   ├── test_ude_parameter_level.py ← Unit: UDE "parameter" level (round-trip, hand-computed
│   │                                   corrections, gradient flow, both parameter constructions)
│   ├── test_ude_constructions.py   ← Unit: named constructions (names, links, bounds, recovery at u=0)
│   ├── test_ude_correction_storage.py ← Unit: base_values_traj + correction_traj reproduce the vector field
│   ├── test_probability_distributions.py ← Unit: start distributions
│   ├── test_multistart_samplers.py ← Unit: samplers (LHS bins, shapes, same key same table), sampled_parameters
│   ├── test_ode_init_configs.py    ← Unit: ode_init options compose (default, method = file name, row sweep)
│   ├── test_hydra_callbacks.py     ← Unit: WriteOdeInitTable writes the table; wrong setup stops the sweep
│   ├── test_ode_init.py            ← Unit: the json's per-parameter start labels
│   ├── test_seed_reproducibility.py ← Integration: same seed same results, different seed different
│   └── test_latin_init_full_pipeline.py ← Integration: 2-start LHS on SIR; each job starts from its row
│
├── scripts/
│   ├── gen_synth_from_prior.py     ← Generate synthetic data from a prior
│   ├── plot_prior_dynamics.py      ← Plot a prior's trajectories
│   └── build_verification_checklist.py ← Build the kinetic-parameter verification checklist
│
├── .github/
│   ├── ISSUE_TEMPLATE/             ← bug_report, feature_request, methodological_question, task
│   ├── pull_request_template.md    ← Changes / Type of Change / Motivation / Testing sections
│   └── workflows/tests.yaml        ← pytest on PRs and pushes to main (whole suite, pytest-xdist)
│
├── notebooks/
│   ├── data_analysis.ipynb
│   ├── saving_loading.ipynb
│   └── ude_analysis.ipynb
│
└── data/
    ├── covid/                      ← COVID-19 case data
    ├── simbaml_synthetic/          ← SimbaML synthetic data (sir_synthetic: SIR_full_0.csv)
    └── synth_from_this_repo/       ← Synthetic trajectories generated with scripts/gen_synth_from_prior.py
```

### Launcher Summary

| Launcher           | Hydra backend          | MLflow             | When to use                              |
| ------------------ | ---------------------- | ------------------ | ---------------------------------------- |
| `local`          | `basic` (sequential) | enabled            | Single runs (`basic_run`, `testing`) |
| `local_parallel` | `joblib` (n_jobs=4)  | **disabled** | Local sweeps / multiruns                 |
| `slurm`          | SLURM submitit         | **disabled** | Cluster jobs                             |

MLflow + SQLite deadlocks under concurrent writes; disabling it at the launcher level is the structural fix.

### Entry Point

| File                | Role                                                                              |
| ------------------- | --------------------------------------------------------------------------------- |
| `main.py`           | Single or multi-run experiments via `@hydra.main`; every multirun aggregated by a callback |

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
main.py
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
│   │   │   └── training_utils      (append_to_store)
│   │   └── loss_functions          (loss_factory)
│   └── training_utils              (save_model)
│
├── src.models.model_builder          (build_model)
├── src.models.model_utils.ode_init   (build_ode_init, model_kinetic_start)
│
├── src.models  (constructed via hydra.utils.instantiate)
│   ├── base_ode.BaseODE        (solver, z0, concrete solve/prediction)
│   │   ├── ude.UDE             (prior + NN correction, flow or deriv level)
│   │   │   ├── model_utils.nn_utils.make_nn_input
│   │   │   └── priors.*        (hydra-instantiated)
│   │   │       └── base_compartment_model.CompartmentModelBase
│   │   │           └── priors.kinetic_params
│   │   └── mlp.MlpNode         (pure-MLP NODE baseline)
│   ├── baselines/              (persistence.Persistence, linear.Linear; no ODE)
│   └── model_utils/
│       ├── nn_utils            (make_nn_input, scale_final_layer_weights)
│       ├── z0_constraints      (factory → constraint callables)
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
└── AbstractModel           Interface main.py uses: train(), forecast(), __call__()
    ├── Persistence         Last training value on every forecast day; nothing is fitted
    ├── Linear              Persistence + a linear correction from the last n_lags values, fitted by
    │                       ridge regression (no epochs); rolls out on its own predictions
    └── BaseODE             Shared ODE infrastructure: solver, step_control, dt0, max_steps,
        │                   predictor, t_scale, N, target_scaler, constraints_fn, autonomous.
        │                   z0_free (trainable leaf), concrete z0 property (constraints),
        │                   concrete solve() via ODETerm(vector_field) on the window's grid_ts,
        │                   concrete prediction(), predict_obs() (map on the grid, read
        │                   off at obs_end). vector_field is abstract.
        │
        ├── UDE             Prior ODE + NN correction, configured by a named construction
        │                   (ude_consistency.CONSTRUCTIONS); u = raw NN output, no final activation:
        │                     process_perturbative    f·(1+α·expm1(u))
        │                     process_replacement     softplus(u)
        │                     parameter_perturbative  L(L⁻¹(p)+α·u), logit link onto (lower, upper)
        │                     parameter_additive      L(L⁻¹(p)+α·u), two-sided softplus onto (lower, upper)
        │                     derivative_additive     dz/dt + α·u
        │                   ode_start (build_ode_init): start values passed into the prior's
        │                     instantiation as overrides; the config is not changed
        │                   interaction_level: "process" — corrects prior processes before assembly
        │                                     "deriv" — corrects assembled dz/dt directly
        │                                     "parameter" — corrects a kinetic rate (e.g. beta)
        │                                       before it feeds the flow equations
        │                   All three levels share one `interaction()` method (obj cast to a
        │                   jax array, corrected via .at[idx] functional updates) — the only
        │                   per-level difference is what obj represents and how the corrected
        │                   result gets used afterward.
        │
        └── MlpNode         Pure-MLP NODE baseline (accepts ode_start and ignores it: no ODE prior).
```

---

### Hydra Config Composition

```
python main.py [overrides]
         │
         ▼
  configs/config.yaml
  ┌──────────────────────────────────────┐
  │  defaults:                           │
  │    - nn: standard                    │
  │    - ode_init: fixed_initial_value   │
  │    - _self_   (defaults the preset   │
  │               can override)          │
  │    - presets: basic_run  ──────────┐ │
  │    - override hydra/job_logging:   │ │
  │        disabled                    │ │
  │  hydra.callbacks.aggregate         │ │
  └──────────────────────────────────────┘
                                        │
                         configs/presets/basic_run.yaml
                         ┌──────────────────────────────────────────┐
                         │ defaults:                                │
                         │   - /architecture: process_perturbative  │
                         │   - /priors:       seir                  │
                         │   - /data:         early_covid_no_scaling│
                         │   - /experiments:  frac_holdout          │
                         │   - /solvers:      tsit5                 │
                         │   - /training:     standard              │
                         │   - /launchers:    local                 │
                         └──────────────────────────────────────────┘
                                │
                                ▼ composed config keys:
                         cfg.architecture  cfg.priors  cfg.data  cfg.nn  cfg.ode_init
                         cfg.training cfg.experiments
                         cfg.solvers  cfg.launchers
```

Key Hydra instantiation points:

| Location                  | What is instantiated                                                               |
| ------------------------- | ---------------------------------------------------------------------------------- |
| `model_builder.py` (`build_model`) | `cfg.architecture.model` → model class (partial, then called with runtime args and `ode_start`) |
| `train_orchestrator.py` | `cfg.training.loss` → loss function or `CombinedLoss`                         |
| `train_orchestrator.py` | `cfg.training.optimizer` → `optax.adam(...)`                                  |
| `ude.py`                | `prior_cfg` → `PriorSeir` or other compartment model; each `ode_start` value passed as an override (config unchanged) |
| Hydra (multistart options) | `hydra.callbacks.ode_init_table` → `WriteOdeInitTable`, once before the jobs |
| Hydra (`config.yaml`, every run) | `hydra.callbacks.aggregate` → `AutomatedMultirunAggregator`; acts only in a multirun |
| `base_ode.py`           | `integration.solver` → `dfx.Tsit5()`                                          |
| `base_ode.py`           | `integration.stepsize_controller` → `dfx.PIDController`                       |

### Runtime Execution Flow

```
[multistart only] WriteOdeInitTable.on_multirun_start → ode_init_<prior>.csv/.json in the sweep
                  folder, once, before the jobs (a wrong setup stops the sweep here)

main()  [hydra.main]
  │
  ├── Tee(stdout → run.log, line-buffered; the only log file, Hydra's job_logging is disabled in config.yaml)
  ├── run_info.json  (get_run_info: environment info not in the config; status "running")
  ├── run_experiment(cfg)   (steps 1-6 below)
  ├── save_run(cfg, history, analysis) → *.npz
  ├── write_run_summary → run_summary.csv; run_info.json status "completed"
  ├── on an exception: status "failed" + error, fail_traceback.log (never re-raised)
  └── always: run_info.json resources (wall/CPU time, peak memory)

After the last job of a multirun: AutomatedMultirunAggregator.on_multirun_end
  → aggregate_multirun (or horizon_aggregator if experiments.train_end is swept)
  → aggregate_<preset>_<data>_<date>/ (sweep_summary.csv, sweep_status.csv, arrays.npz, plots/, sweep.log)

      run_experiment(cfg)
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
        │      ode_start = build_ode_init(cfg)  → this job's row of the table; {} for a single run
        │      build_model(cfg, exp_data, key, ode_start):
        │        instantiate(cfg.architecture.model, _partial_=True)(
        │            key, model_input, t_scale, target_scaler, N_model, ode_start)
        │        → UDE.__init__
        │            ├── hydra.instantiate(prior_cfg) → PriorSeir  (first: BaseODE needs prior.state_names)
        │            │     └── instantiate_kinetic for each β, γ, σ
        │            ├── BaseODE.__init__ (solver, z0, predictor)
        │            ├── nn_raw = tuple(MLP instances)
        │            └── links = one (link, link_inv) per corrected index
        │                 └── scale_final_layer_weights(nn, 1e-4)
        │      run_info.json["start"] = the built model's kinetic parameters
        │
        ├── 4. TRAINING
        │      train_orchestrator(cfg, model_input, model, log_callback)
        │        ├── loss_fn  = loss_factory("mse") or instantiate(CombinedLoss)
        │        ├── check_counts_for_count_loss (startup)
        │        ├── optimizer = instantiate(cfg.training.optimizer)
        │        ├── opt_state = optimizer.init(filter(model, is_array))
        │        └── training_runner(…)
        │              ├── Stage loop [curriculum: n_stage_cap ∈ [start_n…total]]
        │              │     optimizer.init() ← reset per stage
        │              │     slice_window(model_input, 0:n_stage_cap) ← once per stage
        │              │     └── Epoch loop [0 … num_epochs]
        │              │           ┌─JIT─────────────────────────────────┐
        │              │           │ train_step(model, opt_state, …)     │
        │              │           │  filter_value_and_grad(loss_fn)     │
        │              │           │  optimizer.update                   │
        │              │           │  apply_updates                      │
        │              │           └─────────────────────────────────────┘
        │              │           compute_metrics(epoch, loss, model)
        │              │           [print epochs: rmse_loss → RMSE column]
        │              │           append_to_store(metrics, history)
        │              │           [log_callback(metrics, step=epoch)]
        │              │           [early stopping check]
        │              └── return model, history
        │
        ├── 5. POST-TRAINING
        │      model.eqx (always saved; checkpoint.eqx written every training.checkpoint_every epochs)
        │      build_run_analysis(cfg, exp_data, model)
        │        ├── model.solve(full_window) → sol  (on the solver grid)
        │        ├── model.predict_obs(sol, full_window) → preds_raw at the observation days (inv-scaled)
        │        ├── model.prediction(sol.ts, sol.ys) → preds_grid_raw on every grid day (plots)
        │        ├── grid_ts_raw = sol.ts * t_scale; compartments / corrections stay on the grid
        │        ├── scaler_performance (MSE/MAE/RMSE train + forecast)
        │        ├── peak_detection (timing and magnitude)
        │        └── model diagnostics (vector field norms, simplex violations)
        │
        ├── 6. OUTPUT
        │      [if experiments.plotting.master_panel] plot_master_panel(…) → plots/master_panel_*.png
        │      [if experiments.wandb.enabled]  log_run_wandb(wandb_store, plots_dir)
        │      [if experiments.mlflow.enabled] log_run_mlflow(wandb_store, plots_dir)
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
  │       t0=grid_ts[0], t1=grid_ts[-1], dt0, y0=z0, saveat=grid_ts,
  │       stepsize_controller=PIDController,
  │       adjoint=RecursiveCheckpointAdjoint)
  │       │
  │       └── vector_field(t, z)  [called at every internal solver step]
  │               └── physical_rhs(t, z)
  │                     _nn_outputs(t, z):
  │                       x = make_nn_input(t, z, autonomous, nn_input_mode)
  │                         autonomous=True  → z
  │                         "time"           → [t]
  │                         "full_state"     → [t, z]
  │                         "normalized_state" → [t, z/N]
  │                         "fourier_time"   → Fourier features of t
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
        predictor(ts, zs, model) →
          PredictState                    → zs[:, idx]
          PredictDerivSum                 → sum(dz[start:end])
          PredictReadout                  → softplus(readout_mlp(zs))
          PredictPriorFlow                → prior.base_flows[:, flow_index] * t_scale
                                            (uncorrected prior flow)
          PredictFlow                     → modulated_processes[:, flow_index]
                                            (NN-corrected flow)
        noise (optional, configs/noise/, observation_models.py) →
          p(y | prediction) around that mean: nll for obs_nll, std / quantile / sample after training
```

---

### Missing Tests

**Total test suite: 527 tests across 30 files** (`tests/*.py`, collected 2026-11-29) — `test_aggregation.py` (24), `test_curriculum.py` (15), `test_full_pipeline.py` (4, integration/subprocess), `test_hydra_callbacks.py` (6), `test_initial_integration_condition.py` (49), `test_kinetic_params.py` (32), `test_latin_init_full_pipeline.py` (2, integration/subprocess), `test_load_model.py` (1, integration/subprocess), `test_loss_functions.py` (34), `test_multistart_samplers.py` (21), `test_ode_init.py` (1), `test_ode_init_configs.py` (9), `test_ode_start.py` (1), `test_prediction_map_units.py` (15), `test_prediction_shedding.py` (11), `test_preprocess.py` (3), `test_preset_ww_infA.py` (3), `test_prior_common.py` (60), `test_probability_distributions.py` (9), `test_rhs_finiteness.py` (45), `test_run_info.py` (4), `test_scalers.py` (3), `test_seed_reproducibility.py` (3), `test_sir.py` (4), `test_sir_synthetic_data_fit.py` (5), `test_ude_consistency.py` (4), `test_ude_constructions.py` (74), `test_ude_correction_storage.py` (24), `test_ude_parameter_level.py` (8), `test_z0_initialisation.py` (53). CI (`.github/workflows/tests.yaml`) runs the whole suite, integration tests included.

| Area                                                       | Status                                                                                                        |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Prediction maps                                            | Partly resolved —`test_prediction_map_units.py` covers t_scale handling; the other maps are still untested |
| Data pipeline (`load_preprocess`, `build_exp_data`)    | Open                                                                                                          |
| `z0_constraints` / `initial_conditions`                | Partly resolved —`test_z0_initialisation.py` (49 tests)                                                    |

---

### Performance Bottlenecks

**P4 — `compute_metrics` evaluates `model.z0` every epoch** *(open)*
`src/utils/run_logging.py`

`get_initial_latent_state(model)` calls `model.z0` at every epoch inside the hot training loop. For `BaseODE`, `z0` applies softmax/softplus constraints — cheap but still an unnecessary call on epochs where it isn't logged.

---

## Phase 4 — Prioritized Action List

### Medium — test coverage gaps

| #  | Gap                                                       | Status                                          |
| -- | --------------------------------------------------------- | ----------------------------------------------- |
| M6 | `z0_constraints` and `initial_conditions` — no tests | Partly resolved —`test_z0_initialisation.py` |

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
5. Every run always saves `model.eqx` (final weights), `checkpoint.eqx` (latest `{epoch, model, opt_state}`, written via a temporary file so a crash mid-save keeps the old one) and `run_info.json`; `load_model(run_dir)` in `src/utils/load_run.py` rebuilds the model from the saved config via `build_model`. The `local_save` and `save_model` flags no longer exist

6. A multistart writes `ode_init_<prior>.csv` (every run's kinetic start) and `.json` (method, `ode_init_seed`, `jax_version`, the u table) into the sweep folder; each run's `run_info.json` records the start its model actually used (`"start"`), and `summary.csv` has `ode_init_method`, `ode_init_seed`, `ode_init_row`

**Gap**: there is no pinned environment alongside the SLURM configs. `uv.lock` covers local `.venv` runs; cluster jobs use `node_20_3.yml` (conda) which has no equivalent lock file. Cluster and local environments can diverge silently.
