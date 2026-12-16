# Configuration

Configurations are divided into the following core responsibilities

- architecture
- data
- experiments
- launchers
- noise (observation model p(y | prediction) for the `obs_nll` loss; default `null`)
- presets
- priors
- nn
- scripts
- solvers
- training

## Hydra usage

We make extensive use of  [Hydra](https://hydra.cc/) for configuration management in our framework.

Any config value can be overridden from the command line, and config groups (the directories below) can be swapped entirely, e.g.:

```bash
uv run python main.py architecture=process_perturbative priors=sir training.num_epochs=500
```

A `presets/` file bundles a full set of group choices (see `presets/basic_run.yaml` for the default combination). Sweeps over multiple group choices / params are run via `hydra.mode=MULTIRUN` (see `presets/nconservation.yaml`).

## Multistart: several starts per job

A multistart (`ode_init=multistart_latin_hyper_cube` or `multistart_random`) sweeps `ode_init.row` over the table of starts. By default every start is its own job, with its own folder `<sweep>/<row>/`.

`ode_init=multistart_seeds` sweeps the rows the same way, but without a table: the rows differ only in their random key (`run_key` folds the row into `experiments.seed`), so only the network's initial weights change. It is meant for models without an ODE prior, e.g. an ensemble of the LSTM baseline (`architecture=lstm`); with an ODE model the kinetic parameters and z0 keep their yaml values in every row.

For all three, two keys let one job run several starts:

- `ode_init.rows_per_job` (default 1): each job runs rows `row .. row + rows_per_job - 1`, so the sweep has `ceil(n_starts / rows_per_job)` jobs. The training is compiled once per job and reused by every row after the first.
- `ode_init.workers` (default 1): the rows after the first run in this many threads. Needs `experiments.wandb.enabled=false`, `experiments.mlflow.enabled=false` and `experiments.plotting.master_panel=false` (not thread-safe); the run stops with an error otherwise.

Every row still gets its own complete numbered folder `<sweep>/<n>/` (results, `run.log` with only its own output, `run_info.json`, `hydra_config/` with its own row), so aggregation and `load_run` work as before. When only the rows are swept, `n` is the row. When another parameter is swept along with the rows (e.g. `experiments.train_end=20,30`), each job gets its own block of numbers (`n = job × rows_per_job + place in the job`), so no two runs share a folder; the row and the other values are in the folder's `hydra_config/config.yaml`. The job's own folder is `<sweep>/chunk_<job>/`, with `chunk.log` and `chunk_info.json` (wall and CPU time, peak memory, rows completed / failed, workers, node and CPU type). In a row's `run_info.json`, `resources` are its wall time, its thread's CPU time (JAX's compute threads are not in it) and the process's peak memory so far.

On Slurm, give each job as many CPUs as workers and a time limit for all its rows, and pin one CPU type so timings compare:

```bash
uv run python main.py presets=<multistart preset> launchers=slurm ode_init.n_starts=512 \
  ode_init.rows_per_job=8 ode_init.workers=8 \
  experiments.plotting.master_panel=false \
  hydra.launcher.cpus_per_task=8 hydra.launcher.timeout_min=<minutes for 8 rows> \
  +hydra.launcher.additional_parameters.constraint=<cpu type>
```

## Config  Structure


```
├── config.yaml
├── architecture
│   ├── mlp.yaml
│   ├── pure_prior.yaml
│   ├── derivative_additive.yaml
│   ├── parameter_additive.yaml
│   ├── parameter_perturbative.yaml
│   ├── process_perturbative.yaml
│   └── process_replacement.yaml
├── data
│   ├── covid_counts_max.yaml
│   ├── early_covid_no_scaling.yaml
│   ├── seir_misspec_syn.yaml
│   ├── seir_syn.yaml
│   ├── sir_quad_nconservation.yaml
│   └── sir_synthetic.yaml
├── experiments
│   ├── forecast.yaml
│   └── frac_holdout.yaml
├── launchers
│   ├── local.yaml
│   ├── local_parallel.yaml
│   └── slurm.yaml
├── presets
│   ├── basic_run.yaml
│   ├── basic_slurm_allegro_test.yaml
│   ├── nconservation.yaml
│   ├── nconservation_repair.yaml
│   ├── rolling_origin.yaml
│   ├── sir_synthetic.yaml
│   ├── smoke_ude_interactions.yaml
│   ├── testing.yaml
│   └── type_scan.yaml
├── priors
│   ├── seiar.yaml
│   ├── seir.yaml
│   ├── seirs.yaml
│   ├── seis.yaml
│   ├── si.yaml
│   ├── siar.yaml
│   ├── sir.yaml
│   ├── sir_quad.yaml
│   ├── sir_synthetic.yaml
│   ├── sirs.yaml
│   └── sis.yaml
├── scripts
│   └── gen_prior.yaml
├── solvers
│   └── tsit5.yaml
└── training
    ├── curriculum.yaml
    ├── minimal_debug.yaml
    └── standard.yaml
```
