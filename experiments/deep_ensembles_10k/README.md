# Deep ensembles at 10000 epochs

**Question:** in [`deep_ensembles`](../deep_ensembles/README.md), the training loss of the four NLL arms was still falling at epoch 5000; the `mse` and `gaussian` arms had flattened by about epoch 2000. Does training twice as long change the members, the ensemble and its forecast scores?

**What to look for:**
- the NLL arms: success rate, member noise levels (σ, φ, s), WIS / CRPS / coverage against the 5000-epoch ensembles
- `mse` and `gaussian` as controls: they had converged, so they should change little
- the log-normal arm's lower cluster (s ≈ 0.07, worse forecasts), which formed late (epochs ~1700–3800): longer training may grow it

## Setup

Identical to `deep_ensembles` (same five arms, presets, 1000 Latin hypercube starts, seeds, optimiser groups and noise models), except:

|            | deep_ensembles | **this experiment** |
| ---------- | -------------- | ------------------- |
| epochs     | 5000           | **10000**           |
| patience   | 5000           | **10000** (no early stopping) |

The learning-rate schedule is unchanged: exponential decay 0.9995 per epoch, so the learning rate is 8 % of its initial value at epoch 5000 and 0.7 % at epoch 10000. The extra 5000 epochs therefore run at a small learning rate.

The overrides are passed on the command line (`run.sh`: `training.num_epochs=10000 training.patience=10000`) on top of each arm's `deep_ensembles_<arm>` preset; every run's `.hydra/` folder holds the composed config.

## Running

No runs on a laptop; everything runs on allegro.

```bash
./scripts/sync_allegro.sh                         # from the Mac
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/deep_ensembles_10k/run.sh > logs/deep_ensembles_10k.log 2>&1 &
```

5 × 1000 jobs on the `small` partition, all arms submitted at once. Results go to `multirun/deep_ensembles_10k/<stamp>/<arm>/{0..999}/`.

Launched 2026-11-12 21:19, stamp `2026-11-12_21-19-00`, together with [`deep_ensembles_warmup`](../deep_ensembles_warmup/README.md).

## Analysis

The `deep_ensembles` analysis runs on this sweep unchanged: the same groups (good: train MSE of the mean < 1e-2, blow-up > 1e3, fail in between), the ensemble is all good starts, the same scores on days 31–99. See [`deep_ensembles`](../deep_ensembles/README.md#analysis).

```bash
uv run python experiments/deep_ensembles/analyze.py multirun/deep_ensembles_10k/<stamp> --out experiments/deep_ensembles_10k
```

## Results

**Data source:** `multirun/deep_ensembles_10k/2026-11-12_21-19-00/{mse,gaussian,gaussian_hetero,negative_binomial,log_normal}/`. All five arms are complete: 1000 of 1000 starts each. `multirun/` is git-ignored, so the sweep exists only on allegro and locally. The CSVs and figures here were made with:

```bash
uv run python experiments/deep_ensembles/analyze.py multirun/deep_ensembles_10k/2026-11-12_21-19-00 --out experiments/deep_ensembles_10k
```

**Sanity check:** the first 5000 epochs should repeat the `deep_ensembles` runs exactly (same starts, seeds and schedule). The per-epoch training loss is bit-identical over epochs 0–4999 for every start of `mse`, `gaussian`, `negative_binomial` and `log_normal`. In `gaussian_hetero`, 752 of 1000 starts are bit-identical. The other 248 differ from epoch 4–9 on, first at float-rounding level (about 1e-7 relative), and then drift apart. So the `gaussian_hetero` runs are not fully reproducible run to run (cause unknown; the other arms are), and part of its 5k → 10k change below is that noise, not the extra epochs.

### Numbers

Each cell is 5000 epochs → 10000 epochs. Scores are on days 31–99, in cases per day; lower is better.

|                                                         | mse              | gaussian         | gaussian_hetero  | negative_binomial     | log_normal           |
| ------------------------------------------------------- | ---------------- | ---------------- | ---------------- | --------------------- | -------------------- |
| good                                                    | 587 → 595        | 585 → 590        | 533 → 543        | 557 → **627**         | 953 → **991**        |
| WIS                                                     | 1013 → 1031      | 956 → 953        | 894 → 805        | 1169 → **2883**       | 426 → **598**        |
| = width + under-prediction + over-prediction (10k)      | 65 + 957 + 9     | 96 + 851 + 7     | 580 + 218 + 6    | 2816 + 21 + 47        | 334 + 260 + 4        |
| CRPS                                                    | 1113 → 1148      | 1003 → 1057      | 740 → 709        | 1308 → 2028           | 453 → 596            |
| mean \|data − median\|                                  | 1302 → 1338      | 1231 → 1283      | 712 → 756        | 434 → 693             | 671 → 861            |
| coverage of the 50 % / 90 % interval                    | 0 / 12 % → 0 / 12 % | 0 / 28 % → 0 / 22 % | 77 / 99 % → 77 / 99 % | 99 / 100 % → 99 / 100 % | 74 / 100 % → 67 / 100 % |
| members forecasting a second wave (> 2× the data's max) | 1.9 → 2.2 %      | 2.1 → 1.9 %      | 11.6 → 10.3 %    | 25.1 → 30.3 %         | 5.1 → 6.6 %          |
| learned noise (median over good members)                | –                | σ = 0.039 → 0.039 | network         | φ = 12.7 → 13.3       | s = 0.228 → 0.206    |
| aleatoric share of forecast variance (linear)           | 0 %              | 0.02 %           | 0.1 %            | 13 → 11 %             | 1 → 4 %              |

All values are in `summary.csv`. Per-start values are in `results_<arm>.csv`.

**Start by start (5k → 10k):** no good start stops being good, except one in `gaussian_hetero`. The gains are failed starts that cross the 1e-2 line: 8 (`mse`), 5 (`gaussian`), 11 (`gaussian_hetero`), 70 (`negative_binomial`), 38 (`log_normal`). In the negative binomial and log-normal arms these starts sat just above the line at 5000 epochs: their train MSE was 1.0e-2 to 2.1e-2 (median 1.35e-2 and 1.21e-2). For starts that are good at both lengths, the median train MSE barely moves (`mse` 1.53e-3 → 1.52e-3, `log_normal` 2.04e-3 → 1.89e-3, `negative_binomial` 1.83e-3 → 1.36e-3).

### Figures

![Member selection](figures/fig1_selection.png)

![Predictive intervals](figures/fig2_intervals.png)

![Variance split](figures/fig3_variance_split.png)

`figures/fig4_iqr_split.png` is also written by the script.

### Interpretation

1. **Training longer makes the two best probabilistic arms worse, not better.** Negative binomial WIS goes 1169 → 2883 and log-normal 426 → 598, although both arms gain good members and fit the training window slightly better. The extra epochs run at 0.7–8 % of the initial learning rate, so they refine the fits. The refined fits forecast worse.
2. **`mse` and `gaussian` are unchanged, as expected.** The group counts move by under 1 %, σ stays at 0.039, and the scores change by a few percent. They had converged by epoch ~2000.
3. **Negative binomial: the new members are mostly second-wave members.** 41 of the 70 starts that become good forecast a second wave. Among the 557 starts that are good at both lengths, the second-wave set also turns over (41 stop, 50 start; 140 → 149). Together the share goes 25 → 30 %, and the interval width doubles (1118 → 2816). The median moves up with them (error 434 → 693): at 10000 epochs it sits above the data from about day 60 on (`fig2_intervals.png`).
4. **Log-normal: the low-s cluster grows, and the high-s members forecast worse.** At 5000 epochs the good members' s has two clusters with a gap around s ≈ 0.12–0.16: 240 of 953 members below 0.15. At 10000 epochs the gap fills in and 365 of 991 members are below 0.15, while the upper cluster narrows from 0.20–0.34 to 0.20–0.24. The median forecast relative RMSE of the members goes 0.51 → 0.72 in the upper cluster and 0.83 → 0.67 in the lower one. So the two clusters end up forecasting about equally badly. None of the 38 new members forecasts a second wave; the 5.1 → 6.6 % increase comes from members that were already good. The longer training does grow the late cluster, as suspected in "what to look for".
5. **`gaussian_hetero` improves slightly (WIS 894 → 805), within the noise of its non-reproducible runs.** The improvement is mostly width (692 → 580) with fewer second-wave members (11.6 → 10.3 %).
6. **Training loss is not a stopping criterion for the forecast.** In the NLL arms, the training loss still falls after epoch 5000 while the forecast scores get worse. 5000 epochs is the better budget of the two for this setup, and a shorter one may be better still. This experiment does not test shorter budgets.

### Open questions

- **Reproducibility of `gaussian_hetero`:** why 248 of its runs differ at float-rounding level from the 5000-epoch sweep while every other arm is bit-identical. Until this is understood, start-by-start comparisons of `gaussian_hetero` across sweeps are only approximate.
- **Budget:** whether to fix the number of epochs per arm by a forecast-free criterion (e.g. the training loss flattening), or to keep one budget for all arms. Picking the budget by forecast scores would use the forecast window for model selection.
