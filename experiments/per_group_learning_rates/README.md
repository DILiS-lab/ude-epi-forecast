# Per-group learning rates

**Question (issue #84):** with one learning rate for everything, the kinetic parameters (beta,
gamma, sigma) and the initial values (E0, I0) barely move from their starts during training (~3%),
and some starts blow up. Does giving these two groups their own, larger learning rate let them
move, and does it reduce blow-ups?

## Setup

Two arms, identical except for the optimizer:

| arm | preset | learning rate |
|---|---|---|
| single | `configs/presets/per_group_lr_single.yaml` | 1e-3 for everything |
| grouped | `configs/presets/per_group_lr_grouped.yaml` | network 1e-3; kinetic parameters and initial values 5e-2 (`training.param_groups`) |

In both arms every group uses Adam with exponential decay 0.9995 per epoch; only the initial
learning rate differs. The groups are defined in `src/training/optimizers.py`: `model.prior` →
kinetic, `model.z0_params` → initial values, everything else (network weights) → default.

Everything else is the setup of the first `multistart_usefulness` run (2026-11-09):

| | |
|---|---|
| Data | COVID-19 Germany, first wave (`data=covid_counts_max`), 100 days, peak on day 25. Max scaling, fitted on the training window only. |
| Split | train on days 0–30, forecast days 31–99. |
| Model | `architecture=parameter_additive`: SEIR prior, the network corrects `beta` only, network input = time only, so `beta(t)` is a function of time. |
| Prior | `priors=seir_literature_z0`: literature bounds and start ranges; E0 and I0 trainable, drawn log-uniform from [16.5, 66]. |
| Starts | 1000 Latin hypercube starts (`ode_init_seed: 0`, the same table in both arms). Seed = row, so E0/I0 and the network's initial weights are the same per start in both arms. |
| Training | 5000 epochs, no early stopping, MSE loss. |

## Running

```bash
./scripts/sync_allegro.sh                        # from the Mac
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/per_group_learning_rates/run.sh > logs/per_group_learning_rates.log 2>&1 &
```

Both arms run one after the other (up to 256 starts at once each, `small` partition).
Results: `multirun/per_group_learning_rates/<stamp>/{single,grouped}/{0..999}/`.
A few starts locally: `uv run python run_forecast.py presets=per_group_lr_grouped ode_init.n_starts=4`.

## Analysis

```bash
uv run python experiments/per_group_learning_rates/plot.py            # latest <stamp>
```

Groups from the final training loss (same thresholds as `multistart_usefulness`): good < 1e-2,
blow-up > 1e3, fail in between. Writes `results_{single,grouped}.csv` and:

- `figures/fig1_final_loss.png`: final training loss per arm, by group (blow-ups).
- `figures/fig4_start_vs_fitted.png`: starting vs fitted beta/gamma/sigma/E0/I0, one row per arm
  (do the parameters move?). "Median change" = 10^median|log10(fitted/start)| − 1.
- `figures/fig5_fits.png`: fits and forecasts of the same starts in both arms, coloured by their
  group in that arm: up to 15 per group of the single arm, plus every blow-up of the grouped arm.

Caveat: E0/I0 are not in the starts table; their "start" is the first recorded value, which is
after the first optimizer step.

## Results

Pending the rerun. The earlier runs with the same settings (passed as command-line overrides,
2026-11-09) gave:

| | single | grouped |
|---|---|---|
| good / fail / blow-up | 575 / 403 / 22 | 587 / 412 / 1 |
| median change beta, gamma, sigma | 3.7%, 3.0%, 2.4% | 88%, 65%, 58% |
| median change E0, I0 | 3.8%, 4.0% | 99%, 114% |

Blow-ups here are about the training loss. In the grouped arm, several failing fits still forecast
up to ~10⁶ cases/day.
