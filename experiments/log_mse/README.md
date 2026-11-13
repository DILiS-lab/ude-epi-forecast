# MSE on log y

**Question:** in [`deep_ensembles`](../deep_ensembles/README.md), 95 % of the log-normal arm's starts end in a good fit, against 59 % of the MSE arm's. The starts, seeds, optimiser and number of epochs are identical. Does the gain come from the log-normal likelihood, or just from fitting on the log scale?

**Why the two can be nearly the same.** With one global s, the log-normal negative log-likelihood (NLL), as a function of the prediction μ, is

$$\frac{(\log y - \log \mu + s^2/2)^2}{2 s^2} + \log s + \text{const}.$$

That is `log_mse`, (log y − log μ)², with two changes:
- **a shift of s²/2:** the log-normal prediction is the mean; the `log_mse` prediction is closer to the median
- **a factor of 1/s²:** a rescaling of the gradient, which Adam largely cancels

**Hypothesis:** `log_mse` alone reaches about the log-normal success rate. If so, the log scale explains the gain, and the likelihood only adds a calibrated noise level. If not, the learned s, or its interaction with Adam, matters for optimisation.

## Setup

The same setup as the `mse` arm of `deep_ensembles` (= `per_group_lr_grouped`). The only difference is the loss.

|          |                                                                                                                                                                  |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data     | COVID-19 Germany, first wave (`data=covid_counts_max`), 100 days, peak on day 25. Max scaling, fitted on the training window only.                             |
| Split    | train on days 0–30, forecast days 31–99.                                                                                                                         |
| Model    | `architecture=parameter_additive`: SEIR prior, the network corrects `beta` only, network input = time only.                                                     |
| Prior    | `priors=seir_literature_z0`: literature bounds and start ranges; E0 and I0 trainable, drawn log-uniform from [16.5, 66].                                       |
| Starts   | 1000 Latin hypercube starts (`ode_init_seed: 0`), seed = row. These are the same starts as every `deep_ensembles` arm, so results compare start by start.      |
| Training | 5000 epochs, no early stopping. Adam with exponential decay 0.9995 per epoch; network 1e-3, kinetic parameters and initial values 5e-2.                         |
| Loss     | `log_mse`: mean over the training days of (log(μ̃ + 10⁻⁸) − log(ỹ + 10⁻⁸))², on max-scaled values (`src/training/loss_functions.py`). No noise model.            |

Preset: `configs/presets/log_mse_fit.yaml`. Its composed config differs from `deep_ensembles_mse` only in `training.loss` and the preset name.

The comparison arms are not rerun. `analyze.py` reads the `mse` and `log_normal` sweeps of `deep_ensembles` (`multirun/deep_ensembles/2026-11-12_08-35-19/`).

## Running

No runs on a laptop; everything runs on allegro.

```bash
./scripts/sync_allegro.sh                        # from the Mac
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/log_mse/run.sh > logs/log_mse.log 2>&1 &
```

That is 1000 jobs on the `small` partition. Results go to `multirun/log_mse/<stamp>/{0..999}/`.

## Analysis

```bash
uv run python experiments/log_mse/analyze.py      # latest log_mse sweep + latest deep_ensembles stamp
```

The groups are the same as in `deep_ensembles`: the training MSE of the mean in max-scaled units. Good is below 1e-2, blow-up above 1e3, fail in between.

The script writes:
- `results_log_mse.csv`: one row per start
- `summary.csv`: per arm, the groups, success rate, median starting β of good and failed starts, forecast relative RMSE of the good starts (10th / 50th / 90th percentile), and the share of good starts that forecast a second wave
- `crosstab_vs_mse.csv`, `crosstab_vs_log_normal.csv`: the group of each start in `log_mse` against its group in the other arm
- `figures/fig1_train_mse.png`: the train MSE per arm, by group
- `figures/fig2_success_vs_beta.png`: the share of good starts per bin of starting β, one line per arm
- `figures/fig3_fits.png`: the data with every start's fit and forecast, per arm

**Already known from `deep_ensembles`** (`fig2_success_vs_beta.png`, mse and log-normal lines): MSE's success rate falls from 100 % at starting β ≤ 0.3 to about 0 % above β ≈ 3. The log-normal NLL keeps 77–98 % of those high-β starts. So the question is specifically whether `log_mse` also rescues the high-β starts.

## Results

**Data source:** `multirun/log_mse/2026-11-12_13-58-46/`, compared with `multirun/deep_ensembles/2026-11-12_08-35-19/{mse,log_normal}/`. `multirun/` is git-ignored, so the sweeps exist only on allegro and locally. Made with `uv run python experiments/log_mse/analyze.py`.

**Crashed runs.** 918 of the 1000 `log_mse` starts produced results. The other 82 crashed within the first seconds of training: the ODE solver hit `max_steps` (`EquinoxRuntimeError: The maximum number of solver steps was reached`, in each run's `.submitit/*_log.out`). `run_forecast.py` catches the error, so Slurm reports these jobs as COMPLETED, and `run.log` ends after the optimizer printout. No run in any `deep_ensembles` arm crashed this way. The crashes count as their own group, `crash`, and as not good, so every arm's shares are over all 1000 starts.

### Numbers

|                                                        | mse            | **log_mse**        | log_normal       |
| ------------------------------------------------------ | -------------- | ------------------ | ---------------- |
| good / fail / blow-up / crash                          | 587 / 412 / 1 / 0 | **896 / 22 / 0 / 82** | 953 / 43 / 4 / 0 |
| success rate                                           | 58.7 %         | **89.6 %**         | 95.3 %           |
| median starting β: good / fail                         | 0.19 / 4.1     | 0.64 / 8.1         | 0.59 / 7.0       |
| forecast rel. RMSE of good starts, median (10th–90th percentile) | 0.85 (0.73–0.95) | **0.52 (0.29–0.97)** | 0.56 (0.33–1.21) |
| good starts forecasting a second wave                  | 1.9 %          | 2.2 %              | 5.1 %            |

The same start, by group (`crosstab_vs_*.csv`):

| log_normal \ log_mse | good | fail | crash |
| -------------------- | ---- | ---- | ----- |
| good (953)           | 895  | 3    | 55    |
| fail (43)            | 1    | 19   | 23    |
| blow-up (4)          | 0    | 0    | 4     |

| mse \ log_mse | good | fail | crash |
| ------------- | ---- | ---- | ----- |
| good (587)    | 542  | 0    | 45    |
| fail (412)    | 354  | 22   | 36    |
| blow-up (1)   | 0    | 0    | 1     |

### Figures

![Train MSE](figures/fig1_train_mse.png)

![Success vs starting beta](figures/fig2_success_vs_beta.png)

![Fits](figures/fig3_fits.png)

### Interpretation

1. **The hypothesis holds: fitting on the log scale explains the log-normal arm's success rate.** Of the 918 `log_mse` starts that ran, 896 (97.6 %) end good, the same share as log-normal. Start by start, the two arms agree on 914 of the 918 completed starts (895 good in both, 19 fail in both). `log_mse` rescues 354 of the 412 starts that fail under MSE. Most of these start with β > 1, where MSE succeeds 0–35 % of the time and both log-scale losses 70–100 % (`fig2_success_vs_beta.png`). So the log-normal likelihood doesn't make the fit succeed. What it adds on top is the calibrated noise level that gives the predictive intervals of `deep_ensembles`.
2. **The forecasts are as good as log-normal's.** Among good starts, the median forecast relative RMSE is 0.52 for `log_mse` and 0.56 for log-normal, against 0.85 for MSE. `log_mse` has a narrower upper tail (90th percentile 0.97 against 1.21) and fewer second-wave members (2.2 % against 5.1 %). In `fig3_fits.png`, the good fits of both log-scale losses fan out around the forecast data, while MSE's good fits all decay below it.
3. **But `log_mse` crashes in 8 % of starts, and log-normal doesn't.** The 82 crashes are not just the hard, high-β starts. Their median starting β is 0.20, and the same starts end good in 45 cases under MSE and 55 under log-normal. Most crash at small starting β (`fig2_success_vs_beta.png`: the `log_mse` line drops to about 0.8 for β ≲ 0.2), and some at the largest β. A likely cause is the gradient of log μ, which is 1/μ. With a small β the early predictions are tiny, so the first `log_mse` steps are huge and push the parameters into a region where the solver hits `max_steps`. The log-normal NLL has the same 1/μ factor but scaled by 1/s², with s learned from 0.3 upwards. Why that avoids the crashes is not tested here.

**Conclusion:** the log scale, not the likelihood, makes the fit reliable. The log-normal NLL then gets the reliability of `log_mse` without its crashes, plus a noise model. To use `log_mse` as a loss on its own, the early instability needs a fix first. Candidates, not tested:
- clamping log μ, as the observation models do
- a learning-rate warm-up
- a mean warm-up with MSE before switching to `log_mse`
