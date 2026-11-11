# Multistart usefulness

**Claim tested:** with multistart, the fit reliably reaches a good optimum; with a single start it often doesn't.

## Setup

|          |                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data     | COVID-19 Germany, first wave (`data=covid_counts_max`): 100 days of daily new cases, peak on day 25 (5,487). Max scaling, fitted on the training window only.                                                                                                                                                                                                                                         |
| Split    | `experiments=forecast`: train on days 0–30 (`train_end: 30`), forecast days 31–99 (`horizon: 69`).                                                                                                                                                                                                                                                                                              |
| Model    | Parameter-correcting UDE (`architecture=parameter_additive`): SEIR prior, the network corrects `beta` only (`alpha_parameter: [1, 0, 0]`), so `beta(t)` can vary in time (e.g. lockdown). `gamma`, `sigma` stay constant. The corrected `beta(t)` stays within `beta`'s bounds. The network's only input is time (`nn_input_mode: time`), so `beta(t)` is a function of time alone. |
| Prior    | `priors=seir_literature_z0`: kinetic bounds = literature hard bounds, start ranges = literature broad ranges (`configs/priors/kinetic_parameters/`, from `documents/parameter_ranges/kinetic_parameter_ranges.md`). Initial values via the z0 block: S by mass conservation, R0 = 0, E0 and I0 trainable and drawn log-uniform from [16.5, 66] (½–2× the first observation).                   |
| Starts   | 1000 (`ode_init=multistart_latin_hyper_cube`, `n_starts: 1000`, `ode_init_seed: 0`). Each start differs in three ways: `beta`/`gamma`/`sigma` from its Latin hypercube row; E0/I0 and the network's initial weights from its seed (`experiments.seed = ode_init.row`).                                                                                                                    |
| Training | 5000 epochs, no early stopping (`patience: 5000`), so every start gets the same budget. Adam, learning rate 1e-3 with exponential decay 0.9995 per epoch (≈ 8e-5 by epoch 5000), MSE loss.                                                                                                                                                                                                           |
| Compute  | allegro, `small` partition: 1 job per start, 1 CPU, 1900 MB, 20 min limit, up to 256 at once. (`micro` allows only 1 CPU per node, so ~24 jobs at once; a first launch there was cancelled after ~150 starts for being too slow.)                                                                                                                                                                   |

Everything except the cluster settings is in `configs/presets/multistart_usefulness.yaml`.

## Running

```bash
./scripts/sync_allegro.sh                        # from the Mac: copy the working tree to allegro
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/multistart_usefulness/run.sh > logs/multistart_usefulness.log 2>&1 &
```

Results: `multirun/multistart_usefulness/<date_time>/`:

- `ode_init_seir_literature_z0.csv/.json`: the table of starts
- one folder per start (`0/` … `999/`), each with `*_results.npz` holding the losses, the fitted `model/beta`, `model/gamma`, `model/sigma`, the z0 values, the predictions, and the correction trajectory

## Analysis

```bash
uv run python experiments/multistart_usefulness/collect_and_plot.py   # latest sweep
```

The script sorts every start into one of three groups by its final training loss. The final losses
fall into clusters with empty gaps between them, so the thresholds sit in those gaps:

- **good:** final loss below 1e-2 (the best start reaches about 1.4e-3)
- **blow-up:** final loss above 1e3
- **fail:** everything in between

A start counts as a success if it is good. From this the script computes how often a single start succeeds, and how likely it is that at least one of N starts succeeds (N = 1 to 20, by resampling the 1000 runs). Forecast error over days 31–99 is reported too, but it is not part of the success criterion. It writes `results_summary.csv` (one row per start) and these figures:

- `figures/fig1_final_loss.png`: the distribution of final training losses, by group
- `figures/fig2_best_of_n.png`: the chance that the best of N starts is good, against N
- `figures/fig3_start_vs_loss.png`: each start's initial `beta`, `gamma`, `sigma`, E0 and I0 against its final loss
- `figures/fig4_start_vs_fitted.png`: initial against fitted `beta`, `gamma`, `sigma`, E0 and I0
- `figures/fig5_fits.png`: the data with predicted curves for a sample of starts from each group, and the best start
- `figures/fig6_beta_t.png`: the learned `beta(t)` of the good starts

## Results

|                                                                    |                      |
| ------------------------------------------------------------------ | -------------------- |
| good / fail / blow-up                                              | 575 / 403 / 22       |
| single-start success rate                                          | 57.5 %               |
| at least one good start among N = 2 / 3 / 5                        | 82 % / 92 % / 98.6 % |
| best final loss                                                    | 1.43e-3              |
| median final loss, good starts                                     | 1.58e-3              |
| median forecast relative RMSE, good starts (10th–90th percentile) | 0.86 (0.53–1.01)    |
| starts that forecast more than 10⁵ cases per day                  | 372                  |

![Final training loss](figures/fig1_final_loss.png)
![Best of N](figures/fig2_best_of_n.png)
![Start vs final loss](figures/fig3_start_vs_loss.png)
![Start vs fitted](figures/fig4_start_vs_fitted.png)
![Fits](figures/fig5_fits.png)
![beta(t)](figures/fig6_beta_t.png)

What the numbers show:

1. **A single start fails a lot, and a few starts are enough.** A random start ends in a good fit only 57.5 % of the time. With five starts, at least one is good 98.6 % of the time.
2. **The starting `beta` mostly decides whether a start succeeds.** The median starting `beta` is 0.18 for good starts and 3.7 for failed ones, and 93 % of the failed starts begin with `beta` above 1.
3. **The parameters hardly move during training.** `beta`, `gamma`, `sigma`, E0 and I0 end up only 2–4 % (median) away from where they started, so the network absorbs most of the fit. Issue #84 (separate learning rates per parameter group) follows up on this.
4. **Good fits are not necessarily good forecasts.** Nine in ten good starts end with almost the same training loss (1.4e-3 to 1.8e-3), but their forecast errors spread widely (relative RMSE 0.53–1.01).

## Per-group learning rates

The comparison of one learning rate vs per-group learning rates for the kinetic parameters and
initial values (issue #84; earlier in this folder as `kp5e-2_iv5e-2/`) is now its own experiment:
`experiments/per_group_learning_rates/`.
