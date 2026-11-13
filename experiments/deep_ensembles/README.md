# Deep ensembles

**Question (issues #40, #82):** if the good fits of a Latin hypercube multistart are treated as a deep ensemble, and each fit is trained with an explicit observation (noise) model, what forecast uncertainty do we get? How much of it comes from the noise model (aleatoric), and how much from disagreement between the members (epistemic)? And which noise model gives the best probabilistic forecast?

Method: Lakshminarayanan, Pritzel, Blundell (2017), *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)). Each member is trained with a negative log-likelihood (NLL) loss, and the members are combined as a uniform mixture.

## Setup

Identical to the `grouped` arm of [`per_group_learning_rates`](../per_group_learning_rates/README.md). The only differences are the observation model and the loss.

|          |                                                                                                                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data     | COVID-19 Germany, first wave (`data=covid_counts_max`), 100 days of daily new cases, peak on day 25. Max scaling, fitted on the training window only.                               |
| Split    | train on days 0–30, forecast days 31–99.                                                                                                                                            |
| Model    | `architecture=parameter_additive`: SEIR prior, the network corrects `beta` only, network input = time only, so `beta(t)` is a function of time. The prediction is the S→E flow (new cases). |
| Prior    | `priors=seir_literature_z0`: literature bounds and start ranges; E0 and I0 trainable, drawn log-uniform from [16.5, 66].                                                            |
| Starts   | 1000 Latin hypercube starts per arm (`ode_init_seed: 0`, the same table as the earlier experiments). Seed = row, so E0, I0 and the network's initial weights are the same per start in every arm. |
| Training | 5000 epochs, no early stopping. Adam with exponential decay 0.9995 per epoch. Learning rates: network 1e-3; kinetic parameters and initial values 5e-2; noise parameters 1e-2.        |

### Arms

The model's prediction is the **mean** (expected value) of the observation model in every arm, so the ensemble mean averages the same quantity everywhere.

| arm                 | preset                              | observation model p(y \| μ)                         | variance             | learned noise parameter         | loss      |
| ------------------- | ----------------------------------- | --------------------------------------------------- | -------------------- | ------------------------------- | --------- |
| `mse`               | `deep_ensembles_mse`                | none (point prediction)                             | 0                    | –                               | MSE       |
| `gaussian`          | `deep_ensembles_gaussian`           | N(μ, σ²)                                            | σ²                   | σ (start 0.1, max-scaled)       | `obs_nll` |
| `gaussian_hetero`   | `deep_ensembles_gaussian_hetero`    | N(μ, σ(μ)²), σ = softplus(MLP(μ))                   | σ(μ)²                | MLP: width 16, depth 2 (start σ ≈ 0.1) | `obs_nll` |
| `negative_binomial` | `deep_ensembles_negative_binomial`  | NB2 with mean μ, on counts                          | μ + μ²/φ             | φ (start 10)                    | `obs_nll` |
| `log_normal`        | `deep_ensembles_log_normal`         | log y ~ N(log μ − s²/2, s²)                         | (e^{s²} − 1) μ²      | s (start 0.3)                   | `obs_nll` |

- **`mse`** is `per_group_lr_grouped` unchanged. Its ensemble only has epistemic variance.
- **The variance network of `gaussian_hetero`** sees the predicted mean only, so it learns a mean–variance relation.
- **The negative binomial** is evaluated on counts: μ and y are mapped back through the max scaler first.
- **The training losses are in different units per arm.** The negative binomial's NLL is in counts; the Gaussian and log-normal NLLs are in max-scaled units. So final losses are not compared across arms. Member selection uses the MSE of the mean instead (below).
- **The noise parameters have their own learning-rate group** (`training.param_groups.noise`, 1e-2), between the network's 1e-3 and the kinetic parameters' 5e-2. This was chosen without a test.

Code:
- observation models: `src/models/model_utils/observation_models.py`
- config group: `configs/noise/`
- loss: `obs_nll` in `src/training/loss_functions.py`
- optimizer group `noise`: `src/training/optimizers.py`

## Running

No runs on a laptop; everything runs on allegro.

```bash
./scripts/sync_allegro.sh                        # from the Mac
# on allegro, in /data/scratch/$USER/ude-epi-forecast:
nohup bash experiments/deep_ensembles/run.sh > logs/deep_ensembles.log 2>&1 &
```

The arms run one after the other, each with up to 256 starts at once on the `small` partition. That is 5000 jobs in total.

- Results go to `multirun/deep_ensembles/<stamp>/<arm>/{0..999}/`.
- `ARMS="negative_binomial log_normal"` runs a subset of the arms.
- `STAMP=<stamp>` adds arms to an existing folder.

Each start's `*_results.npz` holds `preds_raw` (the predictive mean) and `preds_std_raw` (the predictive standard deviation, in cases per day). It also holds `noise_family` and the per-epoch noise parameters (`model/noise_sigma`, `model/noise_phi`, `model/noise_s`). Every observation model here has two parameters, so the mean, the standard deviation and the family fix each member's predictive distribution at every time point.

## Analysis

```bash
uv run python experiments/deep_ensembles/analyze.py                      # latest <stamp>
uv run python experiments/deep_ensembles/analyze.py --good-max 1e-2 --blowup-min 1e3 --sigma-max <s>
```

### Member selection

The ensemble of an arm is **all of its good starts**. A start is good if its mean prediction fits the training window.

The score is the training MSE of the mean in max-scaled units, computed after training. In the earlier experiments this MSE was the training loss itself. Here it is not (the noise arms train on an NLL), which is why the script recomputes it. This keeps the groups comparable across arms and with `multistart_usefulness` and `per_group_learning_rates`.

- **good:** train MSE < `--good-max` (default 1e-2, as before). With `--sigma-max`, the mean predicted σ on the training window must also be below that value.
- **blow-up:** train MSE > `--blowup-min` (default 1e3)
- **fail:** everything in between

`figures/fig1_selection.png` plots each start's train MSE against its mean predicted σ. The σ check is there for a known NLL failure mode: a start can "explain" a bad mean as noise by predicting a very large variance. **The thresholds are provisional:** they get set in the gaps of this figure once the results exist.

### Ensemble

These are the mean and variance of the uniform mixture of the M members. μ_i and σ_i are member i's predictive mean and standard deviation.

$$\hat\mu_c = \frac{1}{M}\sum_{i=1}^{M}\hat\mu_i, \qquad
\hat\sigma_c^2 = \underbrace{\frac{1}{M}\sum_{i=1}^{M}\hat\sigma_i^2}_{\text{aleatoric}} + \underbrace{\frac{1}{M}\sum_{i=1}^{M}\hat\mu_i^2 - \hat\mu_c^2}_{\text{epistemic}}$$

### Scores (forecast window, days 31–99)

The scores are computed from the mixture's quantiles. Mean ± 2σ is misleading for the skewed negative binomial and log-normal, so the quantiles are read off samples instead:
1. Every member draws 200 values per day from its own predictive distribution.
2. The pooled draws are samples from the mixture.

- **WIS:** weighted interval score (Bracher, Ray, Gneiting, Reich 2021, [arXiv:2005.12881](https://arxiv.org/abs/2005.12881)), from the median and 11 central intervals. This is the COVID-19 Forecast Hub's score.
- **CRPS:** continuous ranked probability score, E|X − y| − ½ E|X − X′|.

Both are in cases per day (lower is better), averaged over the forecast days. `summary.csv` also lists the forecast relative RMSE of μ_c and the share of the forecast-window variance that is aleatoric.

### Outputs

- `results_<arm>.csv`: one row per start (losses, train MSE, mean σ, final noise parameters, group)
- `summary.csv`: one row per arm (groups, M, WIS and its width / under-prediction / over-prediction parts, CRPS, error of the median, 50 % / 90 % coverage, share of second-wave members, relative RMSE of μ_c, aleatoric share, median noise parameter of the members)
- `figures/fig1_selection.png`: train MSE per arm; train MSE against mean σ (noise arms)
- `figures/fig2_intervals.png`: mixture median, 50 % / 90 % intervals and the ensemble mean μ_c
- `figures/fig3_variance_split.png`: aleatoric and epistemic std over time

No μ_c ± 2σ_c band is drawn anywhere. The mixture is strongly skewed: in the `mse` arm, a few good members forecast a second wave of up to ~400,000 cases per day. That puts μ_c − 2σ_c far below zero, although no member predicts negative cases. The symmetric band is not an interval of anything, so intervals come from quantiles only.

## Results

**Data source:** `multirun/deep_ensembles/2026-11-12_08-35-19/{mse,gaussian,gaussian_hetero,negative_binomial,log_normal}/`. All five arms are complete: 1000 of 1000 starts each, 0 failed jobs. The runs used commit `8b5550b` plus the uncommitted observation-model code (each run's `uncommitted.diff`). `multirun/` is git-ignored, so the sweep exists only on allegro and locally. The CSVs and figures here were made with:

```bash
uv run python experiments/deep_ensembles/analyze.py multirun/deep_ensembles/2026-11-12_08-35-19   # default thresholds
```

**Sanity check:** the `mse` arm reproduces the `grouped` arm of `per_group_learning_rates` exactly. The final losses are bit-identical and every start lands in the same group. So adding the observation-model code did not change the deterministic path.

### Numbers

Member selection uses the default thresholds (good: train MSE < 1e-2; blow-up: > 1e3) and no σ cut. The ensemble is all good starts. Scores are on days 31–99, in cases per day; lower is better.

|                                                         | mse              | gaussian          | gaussian_hetero   | negative_binomial | log_normal        |
| ------------------------------------------------------- | ---------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| good / fail / blow-up                                   | 587 / 412 / 1    | 585 / 403 / 12    | 533 / 435 / 32    | 557 / 371 / 72    | **953 / 43 / 4**  |
| M (ensemble size)                                       | 587              | 585               | 533               | 557               | 953               |
| WIS                                                     | 1013             | 956               | 894               | 1169              | **426**           |
| = width + under-prediction + over-prediction            | 82 + 922 + 9     | 153 + 796 + 7     | 692 + 195 + 7     | 1118 + 38 + 14    | 247 + 174 + 5     |
| CRPS                                                    | 1113             | 1003              | 740               | 1308              | **453**           |
| mean \|data − median\|                                  | 1302             | 1231              | 712               | **434**           | 671               |
| coverage of the 50 % / 90 % interval                    | 0 % / 12 %       | 0 % / 28 %        | 77 % / 99 %       | 99 % / 100 %      | 74 % / 100 %      |
| members forecasting a second wave (> 2× the data's max) | 2 %              | 2 %               | 12 %              | 25 %              | 5 %               |
| learned noise (median over good members)                | –                | σ = 0.039 (≈ 215 cases) | σ(μ) (network) | φ = 12.7 (≈ ±28 %) | s = 0.23 (≈ ±23 %) |
| aleatoric share of forecast variance (linear, slide formula) | 0 %         | 0.02 %            | 0.1 %             | 13 %              | 1 %               |

All values are in `summary.csv`. Per-start values are in `results_<arm>.csv`.

### Figures

![Member selection](figures/fig1_selection.png)

![Predictive intervals](figures/fig2_intervals.png)

![Variance split](figures/fig3_variance_split.png)

### Interpretation

1. **The log-normal arm is the best by a wide margin.** Its WIS (426) and CRPS (453) are less than half of every other arm's. It is the only arm that is both reasonably sharp (width 247) and reasonably centred (under-prediction 174).
2. **The log-normal NLL also makes the fit itself far more reliable.** 953 of 1000 starts are good and 4 blow up. In every other arm, 53–59 % are good, with the same starts, optimiser and good-fit test (MSE of the mean). The log-normal NLL is essentially a squared error on log y, which weights the low early counts and the peak evenly. That rescues most of the starts that fail elsewhere. Note that the noise model and the log scale come together in this arm. A `log_mse` arm (squared error on log y, no noise model) would show which of the two is responsible.
3. **Without a noise model, or with a constant one, the ensemble is sharp but wrong.** In `mse` and `gaussian` the good fits agree closely, so the intervals are narrow. But the median decays far too fast after the peak, and the data lies above the intervals almost all the time (50 % coverage: 0 %). Nearly all of their WIS is under-prediction. The constant σ of the `gaussian` arm (about 215 cases) is too wide at low counts and too narrow at the peak.
4. **The negative binomial has the best median but the worst intervals.** Its median tracks the forecast data best (error 434). But its intervals are so wide that the 50 % interval covers 99 % of the days, and width makes up 1118 of its 1169 WIS. Two causes:
   - a quarter of its members forecast a second wave
   - φ ≈ 12.7 treats about ±28 % day-to-day variation as noise, part of which is the weekly reporting cycle
5. **The count-aware likelihoods produce more second-wave members.** The share is 2 % (mse, gaussian), 5 % (log-normal), 12 % (gaussian_hetero) and 25 % (negative binomial). These members fit the training window as well as the others, but their β(t) turns upward after day 30. They dominate μ_c and σ_c: μ_c rises late in every arm while the median does not. For this reason the median is the point forecast here, not μ_c.
6. **Aleatoric vs epistemic.** In the training window, aleatoric dominates in every noise arm: the good members agree to within about 10–20 %. In the forecast window, epistemic dominates. With your slide's formula on y, the forecast-window split is set almost entirely by the second-wave members (aleatoric share 0–13 %). For the negative binomial even its "aleatoric" term is inflated, because the noise variance μ + μ²/φ grows with those members' huge means.

### Open decisions

These change the numbers above and are not made yet:

- **Thresholds:** the 1e-2 good-fit threshold sits in an empty gap only for `mse` and `gaussian`. For `gaussian_hetero`, `negative_binomial` and `log_normal`, the fail distribution starts right at it (`fig1_selection.png`), so M depends on where the line is.
- **Second-wave members:** keep them as real model uncertainty from 31 days of data, or exclude them with a criterion on the forecast? Excluding them would shrink the negative binomial's width the most.
- **Variance split:** the same formula on log(1 + y) gives a much more readable forecast-window split for the count-aware arms. For the negative binomial, noise stays at about ±30 % per day while member disagreement grows to a factor of about 35 by day 99. The single-σ Gaussian's log split is not meaningful at low counts. Whether the log split replaces or complements the linear one is open.

## Caveats

- **Only good fits are members.** The epistemic term therefore measures how much fits that are all good disagree with each other, not how much optimisation runs disagree in general.
- **The members are probably close together.** In `per_group_learning_rates` the good fits were very similar in the training window, but their forecasts spread widely (relative RMSE 0.73–0.95). So the epistemic term may be small in training and large in the forecast.
- **No day-of-week effect.** The weekly reporting cycle in the data is absorbed by the noise models (and the network), which inflates the estimated noise.
- **The noise is independent per day.** The observation models treat each day separately, while the residuals of a smooth fit to daily reports are autocorrelated.
