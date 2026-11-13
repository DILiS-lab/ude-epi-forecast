# Deep ensembles with a mean-only warm-up

**Question:** in [`deep_ensembles`](../deep_ensembles/README.md), the NLL arms train the mean and the noise level together from the first epoch, and their loss was still falling at epoch 5000. [`log_mse`](../log_mse/README.md) showed that fitting the mean on the log scale alone is what makes the log-normal arm's fits reliable. Does fitting the mean first, then switching on the NLL, give better or faster ensembles at the same budget of 5000 epochs?

## Setup

Identical to the four observation-model arms of `deep_ensembles` (presets, 1000 Latin hypercube starts, seeds, optimiser groups, 5000 epochs), except that training has two phases (`training.warmup`, `src/training/train_orchestrator.py`):

| epochs    | loss                       | trained                                                    |
| --------- | -------------------------- | ---------------------------------------------------------- |
| 0–2499    | `mse` or `log_mse` (mean only) | the model; the noise parameters get no gradient and stay at their config init |
| 2500      | switch                     | noise parameters fitted to the warm-up's residuals; optimizer state reset (Adam moments and learning-rate schedules start over) |
| 2500–4999 | `obs_nll`                  | everything, as in `deep_ensembles`                         |

Noise parameters at the switch (`init_from_residuals`, `src/models/model_utils/observation_models.py`), from the training-window residuals of the warm-up's mean:

| noise model       | set to                                                                 |
| ----------------- | ---------------------------------------------------------------------- |
| gaussian          | σ = root mean square residual (maximum likelihood), scaled units       |
| gaussian_hetero   | final bias of the variance network so σ(μ) ≈ the same constant; the network's other weights unchanged |
| negative_binomial | φ by moments on counts: Σ(y − μ)² = Σμ + Σμ²/φ; clipped to [10⁻², 10⁶] |
| log_normal        | s by maximum likelihood: s² = 2(√(1 + mean r²) − 1), r = log y − log μ |

Arms: warm-up loss × noise model, `<warm-up>_then_<noise>`:

| | gaussian | gaussian_hetero | negative_binomial | log_normal |
|---|---|---|---|---|
| **mse** | mse_then_gaussian | mse_then_gaussian_hetero | mse_then_negative_binomial | mse_then_log_normal |
| **log_mse** | log_mse_then_gaussian | log_mse_then_gaussian_hetero | log_mse_then_negative_binomial | log_mse_then_log_normal |

The overrides are passed on the command line (`run.sh`: `+training.warmup.{epochs=2500, loss=..., noise_init=residuals}`) on top of the noise model's `deep_ensembles_<noise>` preset; every run's `.hydra/` folder holds the composed config.

**Expected from earlier experiments:**
- the `mse` warm-up reproduces the `mse` arm's first 2500 epochs exactly (same starts, seeds, loss and learning rates), so its failed starts (41 % at 5000 epochs) will likely stay failed
- the `log_mse` warm-up reproduces the first 2500 epochs of the `log_mse` experiment, so its 82 crashing starts (solver `max_steps` in the first seconds) will crash again

**Note on the loss curves:** `train/loss` switches from the warm-up loss to `obs_nll` at epoch 2500; the two are in different units.

## Running

No runs on a laptop; everything runs on allegro.

```bash
./scripts/sync_allegro.sh                         # from the Mac
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/deep_ensembles_warmup/run.sh > logs/deep_ensembles_warmup.log 2>&1 &
```

8 × 1000 jobs on the `small` partition, all arms submitted at once. Results go to `multirun/deep_ensembles_warmup/<stamp>/<arm>/{0..999}/`.

Launched 2026-11-12 21:19, stamp `2026-11-12_21-19-00`, together with [`deep_ensembles_10k`](../deep_ensembles_10k/README.md).

## Analysis

```bash
uv run python experiments/deep_ensembles_warmup/analyze.py     # latest warm-up stamp + latest deep_ensembles stamp
```

Each warm-up arm is compared with its counterpart in `deep_ensembles` (the same noise model, NLL from epoch 0), start by start. The groups are the same as in `deep_ensembles` and `log_mse`: the training MSE of the mean in max-scaled units. Good is below 1e-2, blow-up above 1e3, fail in between, and crash means the run left no results. The ensemble of an arm is all its good starts, scored with the `deep_ensembles` functions (WIS and its parts, CRPS, 50 / 90 % coverage, median absolute error, second-wave share).

**Speed:** the warm-up arms train with `obs_nll` only from epoch 2500 on. So "faster" is measured as the number of epochs after the switch until a good member's `obs_nll` reaches the counterpart's final median `obs_nll`, and as the share of good members that reach it at all.

The script writes:
- `results_<arm>.csv`: one row per start of each warm-up arm
- `summary.csv`: per arm, the groups, success rate, ensemble scores, final `obs_nll` of the good members (median), the epochs to reach the counterpart's final `obs_nll`, and the noise parameters at the switch and at the end (medians)
- `crosstab_<arm>.csv`: the group of each start in the warm-up arm against its group in the counterpart
- `figures/fig1_groups.png`: groups per arm, one panel per noise model
- `figures/fig2_intervals.png`: ensemble median and 50 % / 90 % intervals, noise model × arm, y-axes shared per row
- `figures/fig3_nll_curves.png`: `obs_nll` of the good members over the epochs (median, 10–90 % band); the warm-up arms from the switch on

## Results

**Data source:** `multirun/deep_ensembles_warmup/2026-11-12_21-19-00/<arm>/`, compared with `multirun/deep_ensembles/2026-11-12_08-35-19/`. All eight arms have 1000 starts. In each `log_mse` arm 82 runs crashed, as expected; the `mse` arms have no crashes. `multirun/` is git-ignored, so the sweeps exist only on allegro and locally. The CSVs and figures here were made with:

```bash
uv run python experiments/deep_ensembles_warmup/analyze.py multirun/deep_ensembles_warmup/2026-11-12_21-19-00 --deep-ensembles multirun/deep_ensembles/2026-11-12_08-35-19
```

**Sanity check:** the warm-up should repeat the first 2500 epochs of the `mse` arm of `deep_ensembles` and of the `log_mse` experiment exactly. The per-epoch training loss over epochs 0–2499 is bit-identical for every start in all eight arms (1000 of 1000 for the `mse` warm-ups, 918 of 918 non-crashed for the `log_mse` warm-ups).

### Numbers

"none" is the counterpart in `deep_ensembles` (NLL from epoch 0). Groups as in `deep_ensembles` (good: train MSE of the mean < 1e-2). Scores are on days 31–99, in cases per day; lower is better. The noise parameter is the median over good members, at the switch → at the end.

| noise model       | warm-up | good / fail / blow-up / crash | WIS      | = width + under + over | CRPS    | mean \|data − median\| | coverage 50 % / 90 % | second wave | noise parameter      |
| ----------------- | ------- | ----------------------------- | -------- | ---------------------- | ------- | ---------------------- | -------------------- | ----------- | -------------------- |
| gaussian          | none    | 585 / 403 / 12 / 0            | 956      | 153 + 796 + 7          | 1003    | 1231                   | 0 / 28 %             | 2.1 %       | σ = 0.039            |
|                   | mse     | **981** / 18 / 1 / 0          | 942      | 69 + 866 + 7           | 1042    | 1274                   | 0 / 13 %             | 0 %         | σ = 0.040 → 0.039    |
|                   | log_mse | 856 / 62 / 0 / 82             | 536      | 128 + 401 + 8          | 603     | 892                    | 13 / 80 %            | 0.5 %       | σ = 0.066 → 0.040    |
| gaussian_hetero   | none    | 533 / 435 / 32 / 0            | 894      | 692 + 195 + 7          | 740     | 712                    | 77 / 99 %            | 11.6 %      | network              |
|                   | mse     | 586 / 413 / 1 / 0             | 883      | 57 + 821 + 5           | 1001    | 1290                   | 0 / 71 %             | 0.5 %       | network              |
|                   | log_mse | 760 / 158 / 0 / 82            | **395**  | 245 + 142 + 8          | **423** | 538                    | 77 / 99 %            | 3.8 %       | network              |
| negative_binomial | none    | 557 / 371 / 72 / 0            | 1169     | 1118 + 38 + 14         | 1308    | **434**                | 99 / 100 %           | 25.1 %      | φ = 12.7             |
|                   | mse     | **952** / 47 / 1 / 0          | 909      | 61 + 845 + 4           | 1030    | 1290                   | 0 / 17 %             | 1.3 %       | φ = 156 → 149        |
|                   | log_mse | 917 / 1 / 0 / 82              | 621      | 114 + 502 + 4          | 701     | 1098                   | 0 / 86 %             | 0.7 %       | φ = 54 → 54          |
| log_normal        | none    | 953 / 43 / 4 / 0              | 426      | 247 + 174 + 5          | 453     | 671                    | 74 / 100 %           | 5.1 %       | s = 0.228            |
|                   | mse     | **997** / 2 / 1 / 0           | 974      | 55 + 916 + 3           | 1109    | 1410                   | 0 / 30 %             | 0.5 %       | s = 0.58 → 0.18      |
|                   | log_mse | 917 / 1 / 0 / 82              | 680      | 177 + 499 + 4          | 748     | 1173                   | 0 / 100 %            | 3.4 %       | s = 0.22 → 0.115     |

**Speed.** Epochs after the switch until a good member's `obs_nll` reaches the counterpart's final median `obs_nll` (median over the members that reach it), the share of good members that reach it, and the final median `obs_nll` of the good members (none / mse / log_mse):

| noise model       | mse warm-up         | log_mse warm-up     | final `obs_nll`: none / mse / log_mse |
| ----------------- | ------------------- | ------------------- | ------------------------------------- |
| gaussian          | 1422 epochs, 22 %   | 1215 epochs, 11 %   | −1.821 / −1.816 / −1.806              |
| gaussian_hetero   | 2231 epochs, 4 %    | 2113 epochs, 19 %   | −2.892 / −2.398 / −2.683              |
| negative_binomial | 1496 epochs, 59 %   | 446 epochs, 99 %    | 6.359 / 6.296 / 5.804                 |
| log_normal        | 741 epochs, 99 %    | 684 epochs, 98 %    | −2.299 / −2.494 / −2.917              |

All values are in `summary.csv`; per-start values in `results_<arm>.csv`; groups start by start against the counterpart in `crosstab_<arm>.csv` (rows: counterpart, columns: warm-up arm).

**Where the extra good members come from (`mse` warm-up).** At the switch, 579 starts are good in every `mse` arm: this is the `mse` arm of `deep_ensembles` at epoch 2500. After the switch, failed starts become good: 407 (gaussian), 40 (gaussian_hetero), 373 (negative binomial), 419 (log-normal). Only a few good starts get lost: 5, 33, 0 and 1. The README's first expectation ("its failed starts will likely stay failed") was therefore wrong for three of the four noise models.

### Figures

![Groups](figures/fig1_groups.png)

![Predictive intervals](figures/fig2_intervals.png)

![Training NLL](figures/fig3_nll_curves.png)

### Interpretation

1. **The warm-up makes fits more reliable, but not the forecasts better.** It raises the success rate in seven of eight arms (not `log_mse_then_log_normal`: 917 against 953), to 95–100 % with the `mse` warm-up for gaussian, negative binomial and log-normal. But the ensembles become narrow: the 50 % interval covers 0 % of the forecast days in six of eight arms. Only `log_mse_then_gaussian_hetero` keeps the counterpart's coverage (77 / 99 %).
2. **With the `mse` warm-up, every noise model forecasts like the `mse` arm.** All four `mse_then_*` ensembles are narrow (width 55–69), their median decays too fast after the peak (median error 1274–1410, against 1302 for `mse`), and nearly all of their WIS is under-prediction. Second-wave members almost disappear (0–1.3 %). The forecast is largely set in the warm-up; the NLL phase does not move it away from the `mse` solution.
3. **The rescued starts: the NLL phase or the restart?** Two things change at the switch: the loss, and the optimizer state (Adam moments reset, learning rates back to their initial values). This experiment cannot tell which one turns ~400 failed starts into good fits. `gaussian_hetero` rescues only 40. A possible reason is that its variance network can explain a poor mean as noise (the large-σ failures in `../deep_ensembles/figures/fig1_selection.png`); this is not tested.
4. **The `log_mse` warm-up is better than the `mse` warm-up for every noise model** (WIS 395–680 against 883–974), consistent with [`log_mse`](../log_mse/README.md): fitting on the log scale fits the low early counts.
5. **`log_mse_then_gaussian_hetero` has the lowest WIS and CRPS of all ensembles so far** (395 / 423, against 426 / 453 for the `log_normal` arm of `deep_ensembles`). It is well calibrated (77 / 99 %) with a moderate width (245). The margin over `log_normal` is small, and `gaussian_hetero` runs are not fully reproducible run to run (see [`deep_ensembles_10k`](../deep_ensembles_10k/README.md#results)), so this does not establish it as the better arm.
6. **A lower training NLL means a smaller noise level, not a better forecast.** For the negative binomial and log-normal, the warm-up arms end with a lower training NLL than their counterparts, and most members get there within ~450–1500 epochs of the switch. They get there by shrinking the noise: φ 12.7 → 54–149 (about ±28 % → ±8–14 % noise), s 0.228 → 0.115–0.18. The ensembles become over-confident, and the log-normal's WIS gets worse (426 → 680 / 974). This is the same pattern as the growing low-s cluster in [`deep_ensembles_10k`](../deep_ensembles_10k/README.md#results).
7. **Answer to the question:** at the same budget of 5000 epochs, the warm-up gives more good members, and reaches the counterpart's training NLL faster for the negative binomial and log-normal. It does not give better ensembles, except possibly `log_mse_then_gaussian_hetero`. For the best arm so far (`log_normal`), both warm-ups make the forecast worse.

### Open questions

- **Separate the loss from the restart:** an arm that only resets the optimizer at epoch 2500 (`mse` → `mse` with a reset), to see whether the restart alone rescues the failed starts.
- **The noise level after the switch:** whether to keep the noise parameters fixed at their residual fit (or train them at a lower learning rate) instead of letting the NLL shrink them.
- **Thresholds:** the groups use the `deep_ensembles` thresholds unchanged; the open threshold decisions there apply here too.
