# Results: can we drop waning immunity from the benchmark?

Plan and decision rule: [waning_experiment_design.md](waning_experiment_design.md), fixed before any forecast
score was looked at. Full run of 2026-12-25: 33,600 runs, 150 starts per model and cut-off, MSE loss.

## Answer

**On COVID-19 (wave 1) and ebola, adding waning to a model doesn't change its forecast.** The largest difference is
0.005 in the main score (MAE ÷ persistence MAE), and a win needs 0.05. On the synthetic curve that has waning, the
same setup finds it clearly.

**The decision rule as written still says "don't drop".** One of its three conditions fails, because of how we
planned to compare the models where the network corrects waning. With a fairer comparison, added after seeing the
scores, all conditions hold.

**What this shows, and what it doesn't.** The ebola curve was simulated without waning (`data/README.md`; not used in
the setup or the decision). So the tie on ebola is the correct answer: adding waning does no harm there. It doesn't show
that waning can be left out when it is present. On COVID-19 (real data) we don't know the true waning rate, only that
leaving waning out didn't cost anything. Before dropping waning we still need a case dataset that has it. In phase 0
those are the two influenza datasets.

## Same model, with and without waning

`pure_prior`, and the UDEs where the network corrects infection. Each of these models exists in both versions.

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 16 | 0 | 5 |
| Ebola | 0 | 21 | 0 | 0 |
| Synthetic, with waning | 12 | 9 | 0 | 0 |
| Synthetic, without waning | 0 | 19 | 2 | 0 |

![Main score against training cut-off, with and without waning](figures/fig2_scores.png)

Main score against training cut-off. Below the dotted line is better than repeating the last training value. Line:
median, band: middle 50 % of the starts that fit with and without waning.

- **COVID-19 and ebola:** the two lines lie on top of each other at every cut-off.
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

**Why the planned comparison is unfair.** All 8 wins come from models where the network corrects waning. They don't
exist without waning, so the plan compared them with a network on infection. That changes two things at once: waning,
and where the network sits. The failed control shows the problem, since these models also "win" on the curve that has
no waning.

**The fairer comparison** uses `pure_prior` without waning instead. The infection rate is then constant on both sides
and only the waning part differs. On COVID-19 and ebola the largest difference is then 0.022. In the 8 cases that
counted as wins, the network on infection had simply forecast worse than no network.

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
a model where the network corrects waning.

## Second opinion: negative binomial noise

COVID-19 and ebola again, trained with a noise model for case counts instead of MSE. This is the pilot, with 20 starts
per model and cut-off. Same model, with and without waning:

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

## Extra: a third UDE

`parameter_perturbative` was added after the results above, to see whether they hold for another construction. Same setup
as the main run (MSE, 150 starts). It doesn't count towards the decision rule. Network on infection, with and without
waning:

| dataset | waning wins | tie | waning loses | too few fits |
|---|---|---|---|---|
| COVID-19 | 0 | 7 | 0 | 0 |
| Ebola | 0 | 7 | 0 | 0 |
| Synthetic, with waning | 5 | 2 | 0 | 0 |
| Synthetic, without waning | 0 | 7 | 0 | 0 |

- **Same answer as the other two UDEs.** The largest difference on COVID-19 and ebola is 0.004.
- With the network on waning, compared with `pure_prior` without waning, all 9 valid comparisons on COVID-19 and ebola are
  ties too.
- `process_replacement` and `derivative_additive` were not tested.

Tables: [tables/parameter_perturbative](tables/parameter_perturbative).

## Limits


- **Two case datasets,** and the ebola one was simulated without waning, so only COVID-19 could have needed it.
- **Fewer than half of the starts fit.** The scores describe the starts that do.
- **MSE mostly reflects the days with many cases,** so a small effect in the tail could be missed. The differences
  on the log scale are small too (`difference_log` in the tables).
- **213 runs crashed,** all of them with waning. They count as failed fits.
- **The second opinion with negative binomial noise has only 20 starts.**

## Tables and code

- [comparisons.csv](tables/comparisons.csv): all 140 comparisons as planned, with fit counts
- [comparisons_vs_pure_prior.csv](tables/comparisons_vs_pure_prior.csv): the same with the fairer comparison
- [best_by_training.csv](tables/best_by_training.csv): the second view

All tables and figures 2 to 4 are made by `analyze.py`.
