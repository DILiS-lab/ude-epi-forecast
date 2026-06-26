# Configuration 

Configurations are divided into the following core responsibilities 

- data
- experiments
- launchers
- models
- presets
- priors
- solvers
- training 

## Hydra usage 

We make extensive use of  [Hydra](https://hydra.cc/) for configuration management in our framework. 

Any config value can be overridden from the command line, and config groups (the directories below) can be swapped entirely, e.g.:

```bash
uv run python run_forecast.py models=ude_flow priors=sirv training.num_epochs=500
```

A `presets/` file bundles a full set of group choices (see `presets/basic_run.yaml` for the default combination). Sweeps over multiple group choices / params are run via `hydra.mode=MULTIRUN` (see `presets/prior_scan.yaml`, `presets/mlp_ude_seed_scan.yaml`).

## Config  Structure


```
├── config.yaml
├── data
│   ├── covid_counts_max.yaml
│   ├── covid_counts_time_indices_max.yaml
│   ├── seir_misspec_syn.yaml
│   ├── seir_syn.yaml
│   └── sir_synthetic.yaml
├── experiments
│   ├── forecast.yaml
│   └── frac_holdout.yaml
├── launchers
│   ├── local.yaml
│   └── slurm.yaml
├── models
│   ├── mlp.yaml
│   ├── mlp_uq.yaml
│   ├── ncde_node.yaml
│   ├── ncde_ude.yaml
│   ├── pure_prior.yaml
│   ├── ude_derivs.yaml
│   ├── ude_flow.yaml
│   └── ude_uq.yaml
├── presets
│   ├── basic_run.yaml
│   ├── basic_slurm_allegro_test.yaml
│   ├── interaction_scan.yaml
│   ├── misspec_demo.yaml
│   ├── mlp_ude_seed_scan.yaml
│   ├── prior_scan.yaml
│   ├── rolling_origin_test.yaml
│   ├── testing.yaml
│   └── training_scan.yaml
├── priors
│   ├── none.yaml
│   ├── seiar.yaml
│   ├── seir.yaml
│   ├── seir_const.yaml
│   ├── seird.yaml
│   ├── seirs.yaml
│   ├── seis.yaml
│   ├── si.yaml
│   ├── siar.yaml
│   ├── sir.yaml
│   ├── sird.yaml
│   ├── sirs.yaml
│   ├── sirv.yaml
│   └── sis.yaml
├── solvers
│   └── tsit5.yaml
└── training
    ├── adaptive_curriculum.yaml
    ├── curriculum.yaml
    ├── minimal_debug.yaml
    ├── monte_carlo.yaml
    ├── short.yaml
    ├── standard.yaml
    ├── standard_uncertainty.yaml
    └── two_stage.yaml
```
