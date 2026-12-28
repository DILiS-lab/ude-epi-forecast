# Can we drop waning immunity from the benchmark study?

Comparison of UDE(SIR) against UDE(SIRS) for several UDEs: 33,600 runs, 150 starts per model and cut-off. How it was done:
[waning_experiment_design.md](waning_experiment_design.md).

## Answer

**We leave waning out of the benchmark for case data from a single wave.** Adding it to a model never clearly improved
the typical forecast (median over the starts) on a case dataset:

| dataset | how it was made | same model with waning, compared to without |
|---|---|---|
| COVID-19 Germany, wave 1 | real | hardly any change |
| Ebola | simulated without waning | hardly any change, but some starts get worse from day 280 on |
| Influenza inpatients | simulated with waning | worse from just before the peak on |
| Synthetic curve with waning (control) | simulated, immune for 180 days | **better, from day 224 on** (peak: day 144) |

"Hardly any change" means a median difference of at most 0.005 in the score below.

**When this doesn't hold.** The last row shows that waning can matter: when immunity is short and training goes on well
after the peak.

## How to read the tables

On each forecast window we divide the Mean Absolute Error (MAE) of the model by the MAE of persistence, the forecast that
repeats the last training value:

$$
\text{score} = \frac{\text{Model MAE}}{\text{Persistence MAE}}
$$

One comparison is one model at one cut-off. For every start where both versions fit the training data, we take the difference
between their scores:

$$
G = \text{score}_\text{waning} - \text{score}_\text{no waning}
  = \frac{\text{MAE}_\text{waning} - \text{MAE}_\text{no waning}}{\text{Persistence MAE}}
$$

Negative means that waning helps. The result of the comparison is the median of G over these starts. This is not always the same
as the difference between the two median scores.

$$
\text{result} =
\begin{cases}
\text{waning wins} & \text{if } \text{median}(G) < -0.05 \\
\text{tie} & \text{if } -0.05 \le \text{median}(G) \le 0.05 \\
\text{waning loses} & \text{if } \text{median}(G) > 0.05
\end{cases}
$$

With fewer than 5 starts where both versions fit, there is no result ("too few fits"). All other comparisons are valid.

## Same model, with and without waning

`pure_prior` (no network), and two UDEs whose neural network corrects infection (`parameter_additive` and
`process_perturbative`). Does waning win or lose at each of the 7 cut-offs?

| dataset | model | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| COVID-19 | `pure_prior` | tie | tie | – | – | – | – | – |
| | both UDEs | tie | tie | tie | tie | tie | tie | tie |
| Ebola | all three | tie | tie | tie | tie | tie | tie | tie |
| Influenza | `pure_prior` | tie | tie | loses | loses | loses | loses | loses |
| | both UDEs | loses | tie | loses | loses | loses | loses | loses |
| Synthetic, with waning | all three | tie | tie | tie | **wins** | **wins** | **wins** | **wins** |
| Synthetic, without waning | `pure_prior` | tie | tie | tie | tie | tie | loses | loses |
| | both UDEs | tie | tie | tie | tie | tie | tie | tie |

"–" means too few fits: no start of `pure_prior` fits COVID-19 from day 37 on. The two UDEs have the same result everywhere. [This
figure](figures/fig1_training_cutoffs.png) shows where the 7 cut-offs lie in each dataset.

The table shows the main run and influenza, which has the same setup. The [smaller extra runs](#does-the-answer-hold) are reported
separately.

The scores at every cut-off are in the [README figure](figures/fig2_scores.png), and for influenza in
[this one](figures/fig5_scores_influenza.png).

**COVID-19: no visible difference.** Forecasts of a UDE (`parameter_additive`, network corrects β) from each cut-off,
without waning on top and with waning below:

![COVID-19: forecasts of a UDE from each cut-off, without and with waning](figures/forecasts/covid_parameter_additive_infection.png)

The bands show how much the starts disagree. They are not uncertainty intervals of the forecast. The model without a network
has no good fits from day 37 on ([plot](figures/forecasts/covid_pure_prior.png)), because its β is constant and can't fall after the
contact ban of 22 March 2020.

**Synthetic curve with waning: waning is needed from day 224 on.** Forecasts of the prior alone:

![Synthetic curve with waning: fits and forecasts with and without waning](figures/fig4_trajectories_synthetic_waning.png)

Without waning, the forecast falls to 0 while the cases level off. From day 280 on, the fitted ω is 0.0056 per day, the true
value (1/180).

**Ebola: the medians are the same, but single starts differ** ([forecasts](figures/forecasts/ebola_pure_prior.png)). Share of
the starts where waning changes the score by more than 0.05:

| dataset | starts where both fit | waning better | waning worse |
|---|---|---|---|
| COVID-19 | 1,426 | 4.5 % | 3.0 % |
| Ebola, up to day 224 | 506 | 1.8 % | 0.6 % |
| Ebola, from day 280 | 503 | 1.2 % | 21.7 % |

## Influenza: waning makes it worse

Forecasts of `pure_prior`, without waning on top and with waning below:

![Influenza: forecasts of pure_prior from each cut-off, without and with waning](figures/forecasts/influenza_pure_prior.png)

- **Waning loses at every cut-off from day 105 on,** just before the peak (day 112). For the prior alone, the score at day 210
  goes from 0.09 to 0.63.
- **At the start of a forecast, waning can look better.** Our score averages over all 5 weeks. After day 105, the median forecast
  of `pure_prior` with waning is closer to the data in the first week, and after day 140 in the first two. Then it stays too high,
  and over all 5 weeks waning loses. We didn't score shorter forecasts, so for 1 week ahead the answer could be different.
- **The population we chose doesn't explain it.** In a check with 5 populations from 0.7 to 4 million, waning was worse in 24
  of 25 cases ([table](tables/influenza/population_check.csv)).

**Why is it worse, if the data were simulated with waning?** Probably because a single noisy wave doesn't show how fast immunity
wanes. A model can contain the right process and still forecast worse if the data can't pin down its rate. `pure_prior` with
waning, medians over the starts where both versions fit:

| trained up to day | fitted duration of immunity (1/ω) | gain in training R² from waning | score with waning | score without |
|---|---|---|---|---|
| 105 | 20 days (the shortest allowed) | 0.002 | 2.85 | 1.53 |
| 140 | 55 days | 0.004 | 0.35 | 0.24 |
| 175 | 149 days | 0.003 | 0.45 | 0.32 |
| 210 | 222 days | 0.002 | 0.63 | 0.09 |
| 245 | 286 days | 0.002 | 2.06 | 0.56 |

- **The fitted duration keeps changing** as more data come in, although the simulation has one fixed value. So most of these
  estimates are wrong.
- **Waning hardly improves the training fit,** so the data say very little about ω.
- **Too much waning keeps the tail too high,** because people become susceptible again too soon. The model without waning is
  closer.

On the synthetic curve with waning, ω can be estimated from day 280 on. It has no noise, and its cases level off instead of
falling to almost 0.

## When the network corrects waning

These models only exist with waning, so we compare them with the prior alone without waning. Then only the waning part
differs.

| dataset | model | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| COVID-19 | both UDEs | tie | tie | – | – | – | – | – |
| Ebola | both UDEs | tie | tie | tie | tie | tie | tie | tie |
| Influenza | `parameter_additive` | tie | tie | loses | loses | tie | tie | **wins** |
| | `process_perturbative` | tie | tie | – | loses | tie | loses | **wins** |
| Synthetic, with waning | both UDEs | tie | tie | tie | **wins** | **wins** | **wins** | **wins** |
| Synthetic, without waning | both UDEs | tie | tie | tie | tie | tie | tie | tie |

"–" means too few fits, and the cut-offs are the same as above. On influenza, waning wins only at the last cut-off (day 245), when
hardly any cases are left.

**Why compare with `pure_prior`?** It has a constant β, like the models here, so only the waning part differs. The other option is
the UDE whose network corrects infection, but then β differs too, and the result says little about waning: waning "wins" 8 of 55
comparisons on COVID-19 and ebola (15 %, above the 10 % of our [decision rule](#does-the-answer-hold)), but also 4 of 25 on the curve that was made without waning
([table](tables/comparisons.csv)).

## Does waning change how often a model fits?

**Only on influenza.** Share of runs that fit the training data well (training R² ≥ 0.8), for the same model with and without
waning, over all cut-offs (3,150 runs per dataset and side):

| dataset | with waning | without waning |
|---|---|---|
| COVID-19 | 45.5 % | 45.6 % |
| Ebola | 33.6 % | 34.6 % |
| Influenza | **53.8 %** | 48.7 % |
| Synthetic, with waning | 55.3 % | 55.2 % |
| Synthetic, without waning | 54.6 % | 54.7 % |

On influenza, the extra good fits come from the two UDEs (55 % with waning, 48 % without) and from day 105 on. They don't lead to
better forecasts, which matches the explanation above: waning gives the model more freedom to follow the noise.

**Per training cut-off,** in % of the 450 runs, with / without waning:

| dataset | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| COVID-19 | 75 / 75 | 67 / 67 | 40 / 40 | 38 / 37 | 36 / 36 | 34 / 33 | 30 / 31 |
| Ebola | 53 / 53 | 33 / 32 | 15 / 15 | 16 / 15 | 39 / 42 | 43 / 46 | 37 / 39 |
| Influenza | 55 / 55 | 54 / 53 | **44** / 38 | **49** / 41 | **58** / 51 | **58** / 52 | **58** / 51 |
| Synthetic, with waning | 56 / 57 | 52 / 52 | 55 / 56 | 56 / 56 | 56 / 56 | 56 / 55 | 56 / 56 |
| Synthetic, without waning | 57 / 57 | 52 / 52 | 54 / 54 | 54 / 55 | 55 / 54 | 55 / 55 | 55 / 55 |

**The runs behind these numbers,** all cut-offs together. For Fulton, R² is on the log scale and the threshold is 0.5:

![Histogram of the training R² with and without waning, one panel per dataset](figures/fig8_training_r2.png)

**The threshold of 0.8 hardly matters for this comparison.** Except on Fulton, most runs either fit well or fail: at most 3.4 % of
the runs of any of these datasets have an R² between 0.5 and 0.8. With a threshold of 0.9, fewer runs count as good fits, mainly on ebola (21.4 % with and
22.4 % without waning), but the gap between with and without waning stays the same to within 0.1 percentage points.

**The scores leave out starts where only one of the two versions fits,** so that both medians come from the same starts. Except on
influenza and ebola, there are hardly any:

| dataset | both fit | only with waning | only without waning |
|---|---|---|---|
| COVID-19 | 1,426 | 8 | 9 |
| Ebola | 1,009 | 49 | 80 |
| Influenza | 1,509 | **187** | 25 |
| Synthetic, with waning | 1,732 | 10 | 7 |
| Synthetic, without waning | 1,707 | 12 | 16 |

## Wastewater: Fulton

**Waning doesn't improve the forecasts here either.** This was a small extra test on real data, influenza A in the wastewater of
Fulton, with UDE(SEIR) against UDE(SEIRS) (`parameter_additive`, network corrects β) and 50 starts
([design](waning_experiment_design.md#wastewater-a-small-test-on-fulton)). We ran it in four settings, because the result could depend
on how many people the model infects (shedding rate) and on the infectious period (γ):

| shedding rate starts at | γ | waning wins | tie | waning loses |
|---|---|---|---|---|
| 300 | [fixed](figures/forecasts/fulton_rate300_gamma_fixed_parameter_additive_ww_infection.png) | 0 | 7 | 0 |
| 300 | [trained](figures/forecasts/fulton_rate300_gamma_trained_parameter_additive_ww_infection.png) | 0 | 7 | 0 |
| 10 | [fixed](figures/forecasts/fulton_rate10_gamma_fixed_parameter_additive_ww_infection.png) | 0 | 6 | 1 |
| 10 | [trained](figures/forecasts/fulton_rate10_gamma_trained_parameter_additive_ww_infection.png) | 0 | 6 | 1 |

Forecasts with the shedding rate starting at 10 and γ fixed, without waning on top and with waning below:

![Fulton: forecasts of UDE(SEIR) and UDE(SEIRS) from each training cut-off](figures/forecasts/fulton_rate10_gamma_fixed_parameter_additive_ww_infection.png)

- **At a shedding rate of 300, waning can hardly matter,** because only about 1 % of the population ever recovers. At 10 it is
  about 35 %. There, waning changes the score by more than 0.05 in over half of the starts, and more often for the worse (39 to
  45 % of the starts) than for the better (14 %).
- **The data don't show how long immunity lasts,** as on influenza. The median fitted duration goes from 20 days to over 3 years,
  depending on the cut-off, and waning improves the training R² (log scale) by at most 0.001.
- **Waning doesn't make the model fit more often:** 73 to 89 % of the runs fit with it, 79 to 98 % without.

**Longer series can be different.** [Schmid et al. (2026)](https://doi.org/10.1038/s44482-026-00038-2) include waning in their UDE
for COVID-19 wastewater, with immunity of about 143 days. Their data from Bonn cover about 24 months, several times as long as that.
Fulton covers 5 months of influenza, so waning has much less time to show.

## Does the answer hold?

**The decision rule is met.** It counts both kinds of models above:

| condition | met? |
|---|---|
| 1. Waning wins at most 10 % of the valid comparisons on COVID-19 and ebola | yes: 0 of 55 |
| 2. On ebola, no model wins at most of the 4 cut-offs from day 224 on | yes: 0 of 4 for every model |
| 3. On the synthetic curve with waning, waning wins from day 224 on | yes: 20 of 20 (5 models, 4 cut-offs) |
| 4. Models with waning don't fit much more often (less than 10 points) | yes: COVID-19 45.5 % with, 45.6 % without; ebola 33.6 % and 34.6 % |
| Control: no wins on the curve without waning, up to day 280 | yes: 0 of 25 |

With influenza and the third UDE counted too, waning wins 3 of 126 in condition 1.

**The extra runs point the same way.** The same model with and without waning:

| extra run | waning wins | tie | waning loses |
|---|---|---|---|
| Negative binomial noise instead of MSE, COVID-19 and ebola | 0 | 32 | 0 |
| `parameter_perturbative`, COVID-19 and ebola | 0 | 14 | 0 |
| `parameter_perturbative`, influenza | 0 | 1 | 6 |
| `parameter_perturbative`, synthetic with waning | **5** | 2 | 0 |
| `parameter_perturbative`, synthetic without waning | 0 | 7 | 0 |
| [Fulton wastewater](#wastewater-fulton) | 0 | 26 | 2 |

They are not in the tables above because they were smaller or added after the main results, and Fulton also has a different model
and loss. The run with negative binomial noise had 20 starts, 10 of its 42 comparisons had too few fits, and 122 of its 2,240 runs
have no result. If the network of `parameter_perturbative` corrects ω, waning wins 1, ties 4 and loses 2 on influenza.

**With only the best-trained UDE of each kind** (highest training R²): no clear difference at 11 of 14 cut-offs on COVID-19 and ebola, and waning is
better at the other 3. Each of these is a single run, chosen among runs that fit almost equally well, so we don't read much
into it. On influenza, waning is better at 1 of 7 cut-offs and worse at 6.

## Limits


- **One score covers the whole forecast window,** so it can hide a benefit that only lasts for part of it, as in the first week
  on influenza. We chose this on purpose: with enough combinations of dataset, cut-off and horizon, waning would win some of them
  by chance. We looked for a benefit that holds across most of them, and found none on the case datasets.
- **Wastewater was only tested on one season in one place,** with one UDE and 50 starts. There was no control with similar noise, so
  we can say that waning doesn't help on Fulton, but not why. 195 of the 2,800 runs crashed, 175 of them with γ trained.
- **Many starts don't fit.** Good fits: COVID-19 39 %, ebola 35 %, synthetic 55 %. The scores describe only those starts. 213
  runs of the main run crashed, all of them with waning.
- **MSE mostly reflects the days with many cases,** so a small effect in the tail could be missed. On COVID-19 and ebola the
  differences on the log scale are small too.
- **Influenza ignores the delay** between infection and hospital, and 278 of its 8,400 runs have no result, mostly because two
  jobs hit the time limit.

## Tables

- [comparisons_vs_pure_prior.csv](tables/comparisons_vs_pure_prior.csv): all 140 comparisons, with fit counts
- [comparisons.csv](tables/comparisons.csv): the same, but models that correct waning are compared with the UDE whose
  network corrects infection
- [best_by_training.csv](tables/best_by_training.csv): only the best-trained UDE with waning and the best-trained one without,
  at each cut-off. Best-trained = highest training R², which here is also the lowest training MSE
- the same tables for [negative binomial noise](tables/uq_pilot), [influenza](tables/influenza) and the
  [third UDE](tables/parameter_perturbative), also [on influenza](tables/influenza_parameter_perturbative)
- [Fulton](tables/fulton): one dataset per setting, 28 comparisons

## Figures

**Forecasts from each cut-off,** without waning on top and with waning below. If the network corrects ω or the R → S flow, the
top panel is `pure_prior`, because without waning there is nothing to correct.

| model | COVID-19 | ebola | influenza |
|---|---|---|---|
| `pure_prior` | [plot](figures/forecasts/covid_pure_prior.png) | [plot](figures/forecasts/ebola_pure_prior.png) | [plot](figures/forecasts/influenza_pure_prior.png) |
| `parameter_additive`, network corrects β | [plot](figures/forecasts/covid_parameter_additive_infection.png) | [plot](figures/forecasts/ebola_parameter_additive_infection.png) | [plot](figures/forecasts/influenza_parameter_additive_infection.png) |
| `parameter_additive`, network corrects ω | [plot](figures/forecasts/covid_parameter_additive_waning.png) | [plot](figures/forecasts/ebola_parameter_additive_waning.png) | [plot](figures/forecasts/influenza_parameter_additive_waning.png) |
| `process_perturbative`, network corrects the S → I flow | [plot](figures/forecasts/covid_process_perturbative_infection.png) | [plot](figures/forecasts/ebola_process_perturbative_infection.png) | [plot](figures/forecasts/influenza_process_perturbative_infection.png) |
| `process_perturbative`, network corrects the R → S flow | [plot](figures/forecasts/covid_process_perturbative_waning.png) | [plot](figures/forecasts/ebola_process_perturbative_waning.png) | [plot](figures/forecasts/influenza_process_perturbative_waning.png) |
| `parameter_perturbative`, network corrects β | [plot](figures/forecasts/covid_parameter_perturbative_infection.png) | [plot](figures/forecasts/ebola_parameter_perturbative_infection.png) | [plot](figures/forecasts/influenza_parameter_perturbative_infection.png) |
| `parameter_perturbative`, network corrects ω | [plot](figures/forecasts/covid_parameter_perturbative_waning.png) | [plot](figures/forecasts/ebola_parameter_perturbative_waning.png) | [plot](figures/forecasts/influenza_parameter_perturbative_waning.png) |

**Scores at every cut-off:** [COVID-19, ebola and the synthetic curves](figures/fig2_scores.png),
[influenza](figures/fig5_scores_influenza.png)

**Training fits and forecasts, one panel per cut-off:** [COVID-19](figures/fig7_trajectories_covid.png) (`parameter_additive`,
network corrects β), and `pure_prior` for [ebola](figures/fig3_trajectories_ebola.png),
[influenza](figures/fig6_trajectories_influenza.png) and the
[synthetic curve with waning](figures/fig4_trajectories_synthetic_waning.png)
