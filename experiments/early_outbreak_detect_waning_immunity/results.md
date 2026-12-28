# Can we drop waning immunity from the benchmark study?

Comparison of UDE(SIR) against UDE(SIRS) for several UDEs.
Plan and decision rule: [waning_experiment_design.md](waning_experiment_design.md), fixed before any forecast
score was looked at.
Full run of 2026-12-25: 33,600 runs, 150 starts per model and cut-off.

## Answer

**We leave waning out of the benchmark for case data from a single wave.** Adding it to a model never clearly improved
the typical forecast (median over the starts) on a case dataset:

| dataset | how it was made | same model with waning, compared to without |
|---|---|---|
| COVID-19 Germany, wave 1 | real | hardly any change |
| Ebola | simulated without waning | hardly any change, but some starts get worse from day 280 on |
| Influenza inpatients (extra control) | simulated with waning | worse from just before the peak on |
| Synthetic curve with waning (control) | simulated, immune for 180 days | **better, from day 224 on** (peak: day 144) |

"Hardly any change" means that the median difference is at most 0.005 in the main score; a win needs 0.05. The
main score is the forecast error (MAE) divided by the error of persistence, the forecast that repeats the last training value (see the [README](README.md)).

**When this doesn't hold.** The last row shows that waning can matter: when immunity is short and training goes on well
after the peak. We didn't test data over several waves, so there waning should stay in.

**The decision rule we fixed beforehand is not fully met.** One of its three conditions fails, because of how we planned
to compare the models where the neural network corrects waning. With a fairer comparison, added after seeing the scores, all
three hold (see "The decision rule"). So the conclusion rests on that fairer comparison and on influenza, which was also
added afterwards.

## Score
On each forecast window we calculate botht the Mean Absolute Error (MAE) of each UDE's prediction against ground truth and the MAE of persistence's prediction against ground truth, we then quotient these numbers to get a fraction
$$
\frac{Model MAE}  { Persistence MAE }
$$

## Same UDE model, with and without waning

`pure_prior`, and the UDEs where the neural network corrects infection rate.
Each of these models exists in both versions.

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 16 | 0 | 5 |
| Ebola | 0 | 21 | 0 | 0 |
| Synthetic, with waning | 12 | 9 | 0 | 0 |
| Synthetic, without waning | 0 | 19 | 2 | 0 |

![Main score against training cut-off, with and without waning](figures/fig2_scores.png)

Main score against training cut-off. Below the dotted line is better than repeating the last training value. Line:
median, band: middle 50 % of the starts that fit with and without waning.

- **COVID-19 and ebola:** the two median lines lie almost on top of each other at every cut-off.
- **Single starts do differ.** Share of the pairs where waning changes the score by more than 0.05 (looked at afterwards,
  not part of the decision rule):

  | dataset | pairs | waning better | waning worse |
  |---|---|---|---|
  | COVID-19 | 1,426 | 4.5 % | 3.0 % |
  | Ebola, up to day 224 | 506 | 1.8 % | 0.6 % |
  | Ebola, from day 280 | 503 | 1.2 % | 21.7 % |

- **Synthetic, with waning:** waning wins at every cut-off from day 224 on, in all three models. The first wave
  peaks around day 145, so waning only shows well after the peak.
- **Synthetic, without waning:** waning never wins. In `pure_prior` it makes the forecast worse at days 336 and 392.
- **Too few fits:** on COVID-19 from day 37 on, `pure_prior` has no good fits, because its infection rate is
  constant and can't fall after the contact ban.

![Ebola: fits and forecasts with and without waning](figures/fig3_trajectories_ebola.png)

![Synthetic curve with waning: fits and forecasts with and without waning](figures/fig4_trajectories_synthetic_waning.png)

Fits and forecasts of `pure_prior` on ebola (top) and on the synthetic curve with waning (bottom). The band shows how
much the starts disagree. It is not an uncertainty interval of the forecast.

## Fit rates and fitted waning rate

A model with waning doesn't fit more often. Good fits (training R² of at least 0.8), over all starts and cut-offs:

| dataset | with waning | without waning |
|---|---|---|
| COVID-19 | 45.5 % | 45.6 % |
| Ebola | 33.6 % | 34.6 % |

Fitted ω in `pure_prior` (median of the good fits, per day):

- **Synthetic, with waning:** 0.0056 from day 280 on, which is the true value (1/180).
- **Ebola:** 0.0002 or less from day 280 on, so the fits switch waning almost off.

## The decision rule

| condition | as planned | fairer comparison (added afterwards) |
|---|---|---|
| 1. waning wins at most 10 % of the valid comparisons on COVID-19 and ebola | **no:** 8 of 55 (15 %) | yes: 0 of 55 |
| 2. no model wins at most of the late cut-offs on ebola | yes: at best 2 of 4 | yes: 0 of 4 |
| 3. waning wins on the synthetic curve with waning, late cut-offs | yes: 20 of 20 | yes: 20 of 20 |
| Fit rate with waning less than 10 points higher | yes | yes |
| Control: waning doesn't win on the curve without waning, up to day 280 | **no:** 4 of 25 are wins | yes: 0 of 25 |

**Why the planned comparison is unfair.** All 8 wins come from models where the neural network corrects waning. They don't
exist without waning, so the plan compared them with a neural network on infection. That changes two things at once: waning,
and where the neural network sits. The failed control shows the problem, since these models also "win" on the curve that has
no waning.

**The fairer comparison** uses `pure_prior` without waning instead. The infection rate is then constant on both sides
and only the waning part differs. On COVID-19 and ebola the largest difference is then 0.022. In the 8 cases that
counted as wins, the neural network on infection had simply forecast worse than no neural network.

This comparison was chosen after seeing the scores, so it is weaker evidence than a planned one. The first section
doesn't depend on it.

## Second view: only the best-trained UDE

At each cut-off, the UDE with the best training fit with waning, against the best one without. On 11 of 14 cut-offs
on COVID-19 and ebola the difference is below 0.05. In the other three, waning is better:

| dataset | cut-off | with waning | without waning |
|---|---|---|---|
| COVID-19 | 25 | 27.38 | 27.74 |
| Ebola | 168 | 0.34 | 0.40 |
| Ebola | 392 | 0.12 | 0.23 |

We don't read much into this. Each number is a single run, and the training R² of the two runs differs by less than
0.0001, so the choice between runs that fit equally well is close to chance. At day 392 the pick with waning is again
a model where the neural network corrects waning. On influenza, the best-trained UDE with waning is better at 1 of 7 cut-offs
(day 105) and worse at the other 6.

## Second opinion: negative binomial noise

COVID-19 and ebola again, trained with a noise model for case counts instead of MSE. This is a pilot, a small run with 20
starts per model and cut-off. Same model, with and without waning:

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 16 | 0 | 5 |
| Ebola | 0 | 16 | 0 | 5 |

- **The answer doesn't depend on the loss.** All 32 valid comparisons are ties, and the largest difference is 0.026.
- Waning doesn't fit more often: 53.3 % with and 52.9 % without on COVID-19, 35.5 % and 39.0 % on ebola.
- **Weaker evidence than the main run:** some ebola comparisons rest on only 5 pairs, the smallest number we count.
  122 of the 2,240 runs have no result, because they crashed or their job hit the time limit. 121 of them are ebola.
- The full run was not done: its slowest jobs would take 15 hours or more.

Tables: [tables/uq_pilot](tables/uq_pilot).

## Extra control: influenza inpatients

Weekly hospital inpatients, simulated with waning. Added after the results above and chosen because it has waning, so it
doesn't count towards the decision rule. 150 starts, MSE, 7 cut-offs from day 35 to 245, forecast of 35 days. Same model,
with and without waning:

| model | waning wins | tie | waning loses |
|---|---|---|---|
| `pure_prior` | 0 | 2 | 5 |
| `parameter_additive`, neural network on infection | 0 | 1 | 6 |
| `process_perturbative`, neural network on infection | 0 | 1 | 6 |

![Influenza: main score against training cut-off](figures/fig5_scores_influenza.png)

![Influenza: fits and forecasts with and without waning](figures/fig6_trajectories_influenza.png)

- **Waning makes the forecast worse from day 105 on**, just before the peak (day 112). In `pure_prior` the score goes from
  0.09 to 0.63 at day 210, for example.
- **Probable reason:** the data are noisy, and ω is one more parameter that can follow the noise. It improves the training
  fit only slightly but keeps the tail of the forecast too high. At days 35 and 105, ω even runs to its upper limit (0.05).
- **Waning does fit a little more often:** 53.8 % of the starts against 48.7 %. That is below the 10 points of our rule.
- With the neural network on waning, compared with `pure_prior` without waning: 2 wins (both at day 245), 7 ties, 4 losses, 1 with
  too few fits.

**The population is a choice.** Inpatients are only a share of the infected, so the model got 1 million people instead of
60 million (see the design document). As a check, we fitted the same curves with ordinary least squares and 5 populations
from 0.7 to 4 million: waning is worse in 24 of 25 cases and better in one
([population_check.csv](tables/influenza/population_check.csv), made by `influenza_population_check.py`).

**Not covered:** the delay between infection and hospital, which the model ignores. 278 of the 8,400 runs have no result,
almost all of them with the neural network on waning, because two jobs hit the time limit.

Tables: [tables/influenza](tables/influenza).

## Extra: a third UDE

`parameter_perturbative` was added after the results above, to see whether they hold for another construction. Same setup
as the main run (MSE, 150 starts). It doesn't count towards the decision rule. neural network on infection, with and without
waning:

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 7 | 0 | 0 |
| Ebola | 0 | 7 | 0 | 0 |
| Synthetic, with waning | 5 | 2 | 0 | 0 |
| Synthetic, without waning | 0 | 7 | 0 | 0 |

- **Same answer as the other two UDEs.** The largest difference on COVID-19 and ebola is 0.004.
- With the neural network on waning, compared with `pure_prior` without waning, all 9 valid comparisons on COVID-19 and ebola are
  ties too.
- `process_replacement` and `derivative_additive` were not tested.

Tables: [tables/parameter_perturbative](tables/parameter_perturbative).

## Limits

- **COVID-19 is the only real dataset,** and in wave 1 few people had recovered, so waning could hardly matter there. The
  other datasets are simulated.
- **Wastewater was not tested,** so the conclusion doesn't cover it.
- **The decision rule rests on two case datasets,** COVID-19 and ebola, and the ebola one was simulated without waning.
  Influenza is an extra control, outside the rule.
- **Fewer than half of the starts fit.** The scores describe the starts that do.
- **MSE mostly reflects the days with many cases,** so a small effect in the tail could be missed. On
  COVID-19 and ebola the differences on the log scale are small too (`difference_log` in the tables).
- **213 runs of the main run crashed,** all of them with waning. They count as failed fits.
- **The second opinion with negative binomial noise has only 20 starts.**

## Tables and code

- [comparisons.csv](tables/comparisons.csv): all 140 comparisons as planned, with fit counts
- [comparisons_vs_pure_prior.csv](tables/comparisons_vs_pure_prior.csv): the same with the fairer comparison
- [best_by_training.csv](tables/best_by_training.csv): the second view
- the same tables for the [second opinion](tables/uq_pilot), [influenza](tables/influenza) and the
  [third UDE](tables/parameter_perturbative)

Tables and figures 2 to 6 are made by `analyze.py`, except `population_check.csv`.
