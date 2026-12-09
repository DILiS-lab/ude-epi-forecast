# Per-group learning rates

**Question (issue #84):** with one learning rate for everything, the kinetic parameters (beta, gamma, sigma) and the initial values (E0, I0) barely move from their starts during training (~3%), and some starts blow up. Does giving these two groups their own, larger learning rate let them move, and does it reduce blow-ups?

## Setup

Two arms, identical except for the optimizer:

| arm     | preset                                        | learning rate                                                                        |
| ------- | --------------------------------------------- | ------------------------------------------------------------------------------------ |
| single  | `configs/presets/per_group_lr_single.yaml`  | 1e-3 for everything                                                                  |
| grouped | `configs/presets/per_group_lr_grouped.yaml` | network 1e-3; kinetic parameters and initial values 5e-2 (`training.param_groups`) |

In both arms every group uses Adam with exponential decay 0.9995 per epoch; only the initial learning rate differs. The groups are defined in `src/training/optimizers.py`: `model.prior` → kinetic, `model.z0_params` → initial values, everything else (network weights) → default.

Rest of the experiment setup:

|          |                                                                                                                                                                               |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data     | COVID-19 Germany, first wave (`data=covid_counts_max`), 100 days, peak on day 25. Max scaling, fitted on the training window only.                                          |
| Split    | train on days 0–30, forecast days 31–99.                                                                                                                                    |
| Model    | `architecture=parameter_additive`: SEIR prior, the network corrects `beta` only, network input = time only, so `beta(t)` is a function of time.                         |
| Prior    | `priors=seir_literature_z0`: literature bounds and start ranges; E0 and I0 trainable, drawn log-uniform from [16.5, 66].                                                    |
| Starts   | 1000 Latin hypercube starts (`ode_init_seed: 0`, the same table in both arms). Seed = row, so E0, I0 and the network's initial weights are the same per start in both arms. |
| Training | 5000 epochs, no early stopping, MSE loss.                                                                                                                                     |

## Running

```bash
./scripts/sync_allegro.sh                        # from the Mac
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/per_group_learning_rates/run.sh > logs/per_group_learning_rates.log 2>&1 &
```

Both arms run one after the other (up to 256 starts at once each, `small` partition).
Results: `multirun/per_group_learning_rates/<stamp>/{single,grouped}/{0..999}/`.

## Analysis

```bash
uv run python experiments/per_group_learning_rates/plot.py            # latest <stamp>
```

Groups from the final training loss (same thresholds as `multistart_usefulness`): good < 1e-2, blow-up > 1e3, fail in between. Writes `results_{single,grouped}.csv` and:

- `figures/fig1_final_loss.png`: final training loss per arm, by group (blow-ups).
- `figures/fig4_start_vs_fitted.png`: starting vs fitted beta/gamma/sigma/E0/I0, one row per arm (do the parameters move?). "Median change" = 10^median|log10(fitted/start)| − 1.
- `figures/fig5_fits.png`: fits and forecasts of all 1000 starts in both arms, coloured by their group in that arm (good and fail curves at low opacity, so density shows; blow-ups opaquer).

Caveat: E0/I0 are not in the starts table; their "start" is the first recorded value, which is after the first optimizer step.

## Results

**Data source:** `multirun/per_group_learning_rates/2026-11-10_09-33-27/{single,grouped}/`, the run with the presets (`presets=per_group_lr_single` / `per_group_lr_grouped`). Both arms are complete: 1000 of 1000 starts each have a `*_results.npz`. The `multirun/` folder is git-ignored, so this sweep exists only locally. The figures and CSVs below were made with:

```bash
uv run python experiments/per_group_learning_rates/plot.py   # picks the latest stamp, 2026-11-10_09-33-27
```

### Numbers

|                                                                | single            | grouped           |
| -------------------------------------------------------------- | ----------------- | ----------------- |
| good / fail / blow-up                                          | 575 / 403 / 22    | 587 / 412 / 1     |
| success rate                                                   | 57.5%             | 58.7%             |
| median change beta, gamma, sigma                               | 3.7%, 3.0%, 2.4%  | 88%, 65%, 58%     |
| median change E0, I0                                           | 3.8%, 4.0%        | 99%, 114%         |
| best final loss                                                | 1.43e-3           | 1.43e-3           |
| median final loss, good starts                                 | 1.58e-3           | 1.53e-3           |
| median forecast rel. RMSE, good starts (10th–90th percentile) | 0.85 (0.53–1.01) | 0.85 (0.73–0.95) |
| starts forecasting > 10⁵ cases/day                            | 372               | 231               |

How the same start is grouped in each arm (rows: single, columns: grouped):

| single \ grouped | good | fail | blow-up |
| ---------------- | ---- | ---- | ------- |
| good (575)       | 574  | 1    | 0       |
| fail (403)       | 13   | 390  | 0       |
| blow-up (22)     | 0    | 21   | 1       |

Per-start values are in `results_single.csv` and `results_grouped.csv`.

### Figures

![Final training loss](figures/fig1_final_loss.png)

![Starting vs fitted values](figures/fig4_start_vs_fitted.png)

![Fits and forecasts](figures/fig5_fits.png)

### Interpretation

1. **The parameters now move.** With one learning rate, the fitted values in `fig4_start_vs_fitted.png` (top row) lie on the diagonal. The kinetic parameters and initial values end within 2–4% of their starts, so whatever the fit needs is absorbed by the network.
   With per-group learning rates (bottom row) they change by a median of 58–114%. For the good starts, beta is pulled into roughly 0.1–1 from both sides: low starts move up, high starts move down. E0 and I0 mostly decrease.
2. **Blow-ups almost disappear, but they turn into failures, not successes.** Blow-ups drop from 22 to 1. Of the 22 starts that blow up with one learning rate, 21 end as fails in the grouped arm and none as good. The larger learning rate removes the divergence but does not rescue these starts.
3. **The success rate barely changes (57.5% → 58.7%).** 574 of 575 good starts stay good, and only 13 of 403 fails become good. In both arms, the starting beta mostly decides whether a start succeeds: the median starting beta is about 0.18 for good starts and about 4 for fails, and over
   90% of fails start with beta > 1. Moving the parameters faster does not get these starts out of the region they begin in.
4. **The good fits are equally good.** Best and median training losses are the same in both arms, and so is the median forecast error (rel. RMSE 0.85). The grouped arm's good forecasts are less spread out (10th–90th percentile 0.73–0.95 vs 0.53–1.01). In `fig5_fits.png`, the good fits in both arms match the training window but decay faster than the data after the peak, so they underpredict the tail. This is a forecasting limitation of the model that does not depend on the learning rate.
5. **The failures collapse into one mode.** In the grouped arm, the fail losses cluster around ~0.2 (`fig1_final_loss.png`, one tall bar), whereas with one learning rate they spread from ~0.03 to ~1. In `fig5_fits.png`, these fails grow exponentially through the training window and level off at ~10⁶ cases/day. In `fig4_start_vs_fitted.png`, part of this group drives sigma down to ~0.02–0.03 from high starting values. Fewer starts forecast absurd case counts (> 10⁵/day: 372 → 231), but the grouped fails still forecast up to ~10⁶ cases/day. "Blow-up" here refers to the training loss, not the forecast.

**Conclusion:** per-group learning rates fix what issue #84 is about: the kinetic parameters and initial values are now actually fitted, and training-loss blow-ups are gone. They do not improve the success rate or the quality of the best fits and forecasts. The remaining failures are mostly starts with a high starting beta, so the next lever is the start range for beta (or how starts are drawn), not the optimizer.
