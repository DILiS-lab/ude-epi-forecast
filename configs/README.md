# Configuration

Configurations are divided into the following core responsibilities

- architecture
- data
- experiments
- launchers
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
uv run python run_forecast.py architecture=process_perturbative priors=sir training.num_epochs=500
```

A `presets/` file bundles a full set of group choices (see `presets/basic_run.yaml` for the default combination). Sweeps over multiple group choices / params are run via `hydra.mode=MULTIRUN` (see `presets/nconservation.yaml`).

## Config  Structure


```
├── config.yaml
├── architecture
│   ├── derivative_additive.yaml
│   ├── mlp.yaml
│   ├── mlp_uq.yaml
│   ├── parameter_additive.yaml
│   ├── parameter_perturbative.yaml
│   ├── process_perturbative.yaml
│   ├── process_replacement.yaml
│   ├── pure_prior.yaml
│   ├── transforms
│   │   ├── log.yaml
│   │   └── no_transform.yaml
│   └── ude_uq.yaml
├── data
│   ├── covid_counts_max.yaml
│   ├── early_covid_no_scaling.yaml
│   ├── seir_misspec_syn.yaml
│   ├── seir_syn.yaml
│   ├── seir_syn_index.yaml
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
│   ├── heteroscedastic.yaml
│   ├── nconservation.yaml
│   ├── nconservation_repair.yaml
│   ├── rolling_origin.yaml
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
│   ├── sirs.yaml
│   └── sis.yaml
├── scripts
│   └── gen_prior.yaml
├── solvers
│   └── tsit5.yaml
└── training
    ├── curriculum.yaml
    ├── minimal_debug.yaml
    ├── standard.yaml
    ├── standard_uncertainty.yaml
```
