# Configuration 

Configurations are divided into the following core responsibilities 

- architecture
- data
- experiments
- launchers
- presets
- priors
- scripts
- solvers
- training 

## Hydra usage 

We make extensive use of  [Hydra](https://hydra.cc/) for configuration management in our framework. 

Any config value can be overridden from the command line, and config groups (the directories below) can be swapped entirely, e.g.:

```bash
uv run python run_forecast.py architecture=ude_flow priors=sir training.num_epochs=500
```

A `presets/` file bundles a full set of group choices (see `presets/basic_run.yaml` for the default combination). Sweeps over multiple group choices / params are run via `hydra.mode=MULTIRUN` (see `presets/prior_scan.yaml`).

## Config  Structure


```
├── config.yaml
├── architecture
│   ├── mlp.yaml
│   ├── mlp_uq.yaml
│   ├── pure_prior.yaml
│   ├── ude_derivs.yaml
│   ├── ude_flow.yaml
│   └── ude_uq.yaml
├── data
│   ├── covid_counts_max.yaml
│   ├── covid_counts_time_indices_max.yaml
│   ├── seir_misspec_syn.yaml
│   ├── seir_syn.yaml
│   ├── seir_syn_index.yaml
│   └── sir_synthetic.yaml
├── experiments
│   ├── forecast.yaml
│   └── frac_holdout.yaml
├── launchers
│   ├── local.yaml
│   └── slurm.yaml
├── presets
│   ├── alpha_scan_baseline.yaml
│   ├── alpha_scan_derivs.yaml
│   ├── alpha_scan_flow.yaml
│   ├── basic_run.yaml
│   ├── basic_slurm_allegro_test.yaml
│   ├── prior_scan.yaml
│   ├── rolling_origin.yaml
│   ├── testing.yaml
│   └── ude_interaction_rolling_origin.yaml
├── priors
│   ├── none.yaml
│   ├── seiar.yaml
│   ├── seir.yaml
│   ├── seir_beta_asym_gaussian.yaml
│   ├── seir_beta_dub_logistic.yaml
│   ├── seird.yaml
│   ├── seirs.yaml
│   ├── seis.yaml
│   ├── si.yaml
│   ├── siar.yaml
│   ├── sir.yaml
│   ├── sird.yaml
│   ├── sirs.yaml
│   └── sis.yaml
├── scripts
│   └── gen_prior.yaml
├── solvers
│   └── tsit5.yaml
└── training
    ├── curriculum.yaml
    ├── minimal_debug.yaml
    ├── short.yaml
    ├── standard.yaml
    ├── standard_uncertainty.yaml
    └── two_stage.yaml
```
