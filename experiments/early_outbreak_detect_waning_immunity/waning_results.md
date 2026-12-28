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
after the peak. We didn't test data over several waves, so there waning should stay in.

## How to read the tables

On each forecast window we divide the Mean Absolute Error (MAE) of the model by the MAE of persistence, the forecast that
repeats the last training value:

$$
\text{score} = \frac{\text{Model MAE}}{\text{Persistence MAE}}
$$

One comparison is one model at one cut-off. We take the median difference between the scores with and without waning, over
the starts where both versions fit the training data.

- **Waning wins or loses:** the median score is better or worse by more than 0.05. **Tie:** in between.
- **Too few fits:** fewer than 5 starts where both versions fit. All other comparisons are valid.

## Same model, with and without waning

`pure_prior` (no network), and two UDEs whose neural network corrects infection:

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 16 | 0 | 5 |
| Ebola | 0 | 21 | 0 | 0 |
| Influenza | 0 | 4 | 17 | 0 |
| Synthetic, with waning | 12 | 9 | 0 | 0 |
| Synthetic, without waning | 0 | 19 | 2 | 0 |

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
- **Probable reason:** the data are noisy, and ω is one more parameter that can follow the noise. It improves the training
  fit only slightly and keeps the tail of the forecast too high.
- **The population we chose doesn't explain it.** In a check with 5 populations from 0.7 to 4 million, waning was worse in 24
  of 25 cases ([table](tables/influenza/population_check.csv)).

## When the network corrects waning

These models only exist with waning, so we compare them with the prior alone without waning. Then only the waning part
differs.

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 4 | 0 | 10 |
| Ebola | 0 | 14 | 0 | 0 |
| Influenza | 2 | 7 | 4 | 1 |
| Synthetic, with waning | 8 | 6 | 0 | 0 |
| Synthetic, without waning | 0 | 14 | 0 | 0 |

**We changed this comparison after seeing the scores.** At first we compared with the UDE whose network corrects infection.
That changes two things at once, and waning then "wins" 8 of 55 comparisons on COVID-19 and ebola (15 %), but also 4 of 25 on
the curve that has no waning.

## Does the answer hold?

**The decision rule is met.** It counts both kinds of models above:

| condition | met? |
|---|---|
| 1. Waning wins at most 10 % of the valid comparisons on COVID-19 and ebola | yes: 0 of 55 |
| 2. On ebola, no model wins at most of the 4 cut-offs from day 224 on | yes: 0 of 4 for every model |
| 3. On the synthetic curve with waning, waning wins from day 224 on | yes: 20 of 20 (5 models, 4 cut-offs) |
| Models with waning don't fit much more often (less than 10 points) | yes: COVID-19 45.5 % with, 45.6 % without; ebola 33.6 % and 34.6 % |
| Control: no wins on the curve without waning, up to day 280 | yes: 0 of 25 |

With influenza and the third UDE counted too, waning wins 3 of 126 in condition 1.

**With negative binomial noise instead of MSE:** all 32 valid comparisons of the same model on COVID-19 and ebola are ties.
This was a small run with 20 starts, and 122 of its 2,240 runs have no result.

**With a third UDE,** `parameter_perturbative`: all 14 comparisons of the same model on COVID-19 and ebola are ties. On the
synthetic curve with waning, it wins 5 of 7. On influenza, waning loses at 6 of 7 cut-offs and never wins. If the network
corrects ω, waning wins 1, ties 4 and loses 2 there.

**With only the best-trained UDE of each kind** (highest training R²): no clear difference at 11 of 14 cut-offs on COVID-19 and ebola, and waning is
better at the other 3. Each of these is a single run, chosen among runs that fit almost equally well, so we don't read much
into it. On influenza, waning is better at 1 of 7 cut-offs and worse at 6.

## Limits

- **COVID-19 is the only real dataset,** and in wave 1 few people had recovered, so waning could hardly matter there. The
  other datasets are simulated.
- **Wastewater was not tested,** so the conclusion doesn't cover it.
- **Many starts don't fit.** Good fits: COVID-19 39 %, ebola 35 %, synthetic 55 %. The scores describe only those starts. 213
  runs of the main run crashed, all of them with waning.
- **MSE mostly reflects the days with many cases,** so a small effect in the tail could be missed. On COVID-19 and ebola the
  differences on the log scale are small too.
- **Influenza ignores the delay** between infection and hospital, and 278 of its 8,400 runs have no result, mostly because two
  jobs hit the time limit.

## Tables

- [comparisons_vs_pure_prior.csv](tables/comparisons_vs_pure_prior.csv): all 140 comparisons, with fit counts
- [comparisons.csv](tables/comparisons.csv): the same with the first comparison, against the network on infection
- [best_by_training.csv](tables/best_by_training.csv): only the best-trained UDE with waning and the best-trained one without,
  at each cut-off. Best-trained = highest training R², which here is also the lowest training MSE
- the same tables for [negative binomial noise](tables/uq_pilot), [influenza](tables/influenza) and the
  [third UDE](tables/parameter_perturbative), also [on influenza](tables/influenza_parameter_perturbative)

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
