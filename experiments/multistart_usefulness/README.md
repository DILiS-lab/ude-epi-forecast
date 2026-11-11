# Multistart usefulness

**Claim tested:** with multistart, the fit reliably reaches a good optimum; with a single start it
often doesn't.

## Setup

| | |
|---|---|
| Data | COVID-19 Germany, first wave (`data=covid_counts_max`): 100 days of daily new cases, peak on day 25 (5,487). Max scaling, fitted on the training window only. |
| Split | `experiments=forecast`: train on days 0–30 (`train_end: 30`), forecast days 31–99 (`horizon: 69`). |
| Model | Parameter-correcting UDE (`architecture=parameter_additive`): SEIR prior, the network corrects `beta` only (`alpha_parameter: [1, 0, 0]`), so `beta(t)` can vary in time (e.g. lockdown). `gamma`, `sigma` stay constant. The corrected `beta(t)` stays within `beta`'s bounds. The network's only input is time (`nn_input_mode: time`), so `beta(t)` is a function of time alone. |
| Prior | `priors=seir_literature_z0`: kinetic bounds = literature hard bounds, start ranges = literature broad ranges (`configs/priors/kinetic_parameters/`, from `documents/parameter_ranges/kinetic_parameter_ranges.md`). Initial values via the z0 block: S by mass conservation, R0 = 0, E0 and I0 trainable and drawn log-uniform from [16.5, 66] (½–2× the first observation). |
| Starts | 1000 (`ode_init=multistart_latin_hyper_cube`, `n_starts: 1000`, `ode_init_seed: 0`). Each start differs in three ways: `beta`/`gamma`/`sigma` from its Latin hypercube row; E0/I0 and the network's initial weights from its seed (`experiments.seed = ode_init.row`). |
| Training | 5000 epochs, no early stopping (`patience: 5000`), so every start gets the same budget. Adam, learning rate 1e-3 with exponential decay 0.9995 per epoch (≈ 8e-5 by epoch 5000), MSE loss. |
| Compute | allegro, `small` partition: 1 job per start, 1 CPU, 1900 MB, 20 min limit, up to 256 at once. (`micro` allows only 1 CPU per node, so ~24 jobs at once; a first launch there was cancelled after ~150 starts for being too slow.) |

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

A few starts locally: `uv run python run_forecast.py presets=multistart_usefulness ode_init.n_starts=4`.

## Analysis (planned)

- **Success** = final training loss within X % of the best final training loss over all 1000
  starts. X is chosen after looking at the loss distribution.
- **Single-start failure rate:** the fraction of starts that don't succeed, i.e. the chance that
  one random start fails.
- **P(best of N succeeds) vs N:** resample subsets of N starts (N = 1 … 1000) from the 1000 runs.
  This curve is the main result.
- **Reference:** the default single start (`seir.yaml`'s values: `beta` 0.1, `gamma` 0.5, `sigma` 0.1).
- **Alongside:** the final-loss distribution, start → end plots for `beta`/`gamma`/`sigma`, and
  forecast error over days 31–99. Forecast error is reported, but it is not the success criterion.

## Checks before the full run (2026-11-09)

- **Smoke test** (4 starts, 20 epochs, `process_perturbative`): the cluster pipeline works end to end.
- **Timing** (3 starts, 500 epochs, this setup at lr 2e-2): ~22 s per run, mostly JIT compilation;
  peak memory 1.1–1.33 GB. Every start collapsed: the network drove the effective `beta` to ≈ 0, the
  modelled outbreak died out, and the predictions stayed flat near 0.
- **Learning rate** (3 starts × {2e-2, 5e-3, 1e-3}, 500 epochs): 2e-2 collapsed 3/3 starts, 5e-3
  collapsed 1/3, 1e-3 collapsed none (but learns slower). Hence lr 1e-3. These ran with the network
  input `full_state` (`[t, S, E, I, R]`): runs that fit the training window then forecast
  exponential growth (millions of cases per day by day 99, forecast relative RMSE ~1000).
- **Time-only input** (3 starts, lr 1e-3, 500 epochs, `nn_input_mode: time`): two starts fit well
  (train relative RMSE 0.12 and 0.16, still improving; forecast relative RMSE 0.71 and 0.35, peak
  ~5,000 cases/day like the data). The third (`beta` start 2.45) fails: its best loss is at epoch
  38, then it degrades (train relative RMSE 1.27, forecast exploding). Hence `nn_input_mode: time`.

## Per-group learning rates

The comparison of one learning rate vs per-group learning rates for the kinetic parameters and
initial values (issue #84; earlier in this folder as `kp5e-2_iv5e-2/`) is now its own experiment:
`experiments/per_group_learning_rates/`.

## Known issue

With time as the network's input, `beta(t)` after day 30 is extrapolation: training only covers
t ≈ 0–0.3 of the scaled time axis. The good starts in the check forecast sensibly, but nothing
constrains the network beyond the training window. This doesn't affect the multistart claim, which
is judged on training loss.
