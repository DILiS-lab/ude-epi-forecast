# Waning Immunity Detection in Early Outbreak

## Abstract

One of our ODE priors, SIRS,
has waning immunity: people who have recovered can lose their protection and become susceptible again (R → S). Keeping SIRS
costs about 0.9 million runs, so we first wanted to know whether waning immunity is detectable within a single wave, and whether it is beneficial
for forecasting accuracy.

We trained SIR versus SIRS and UDE(SIR) versus UDE(SIRS) models, and compared their forecasts, starting from seven different days of each
epidemic. The data were COVID-19 in Germany (wave 1), simulated ebola and influenza, and two synthetic curves, one with
SIRS and one with SIR, to check that we would notice waning if it were there.

On the synthetic curve with waning, the models with waning forecast clearly better once the wave is
well past its peak. On COVID-19 and ebola, waning hardly changes the typical forecast. On influenza it makes the forecast
worse, even though those data were simulated with waning. So we leave SIRS out for case counts from a single wave.

| | with waning | without waning |
|---|---|---|
| ODE alone (`pure_prior`) | SIRS | SIR |
| UDE, network corrects infection | UDE(SIRS) | UDE(SIR) |
| UDE, network corrects waning | UDE(SIRS) | SIR (`pure_prior`), as SIR has no waning to correct |

Each row is one comparison. In every row, the two sides differ only in the waning flow (R → S). The UDEs are
`parameter_additive` and `process_perturbative`.

![Data and forecast error at each training cut-off, with and without waning](figures/fig2_scores.png)

**How to read these graphs.** The top row is the data. Each dot below is the median forecast error of the models trained up to that
day, divided by the error of persistence, the forecast that just repeats the last known value. Below 1 the model beats
persistence. Where orange (with waning) and blue (without) lie on top of each other, waning makes no difference to the
median. Second row: `pure_prior`, the ODE alone. Third row: a UDE whose neural network corrects the infection rate β. Bottom
row: a UDE whose neural network corrects the waning rate ω, compared with `pure_prior` without waning. Both UDEs are
`parameter_additive`.

## What the forecasts look like

Each colour is one training cut-off. The line is the median forecast, the bands are the middle 50 % and 90 % of the runs. SIR
is on top, SIRS below.

**Which runs are included.** Only the runs that fit the training data well (training R² ≥ 0.8). The 50 % and 90 % bands use the
same runs, and "x of 150 fit well" above each forecast tells you how many that is. SIR and SIRS are filtered separately, so the
two panels can contain different starts. The score plots are stricter: they only use starts that fit well both with and
without waning.

**COVID-19, a UDE whose network corrects β:** the two look the same.

![COVID-19: forecasts of UDE(SIR) and UDE(SIRS) from each training cut-off](figures/forecasts/covid_parameter_additive_infection.png)

**Influenza, the ODE alone:** with waning, the forecasts from day 105 on come down too slowly.

![Influenza: forecasts of SIR and SIRS from each training cut-off](figures/forecasts/influenza_pure_prior.png)

The forecasts of all models are linked at the end of [waning_results.md](waning_results.md#figures).

## Where to find what

- [waning_experiment_design.md](waning_experiment_design.md): what we did. Models, data, cut-offs, configs, and how to run it
  again.
- [waning_results.md](waning_results.md): what came out. Tables, forecast plots and limits.
- [Guidebook](../../documents/ude_repo_guidebook.pdf): the UDE constructions (sections 1.1 and 1.2), the SIR and SIRS models
  (2.3 and 2.4), the priors chosen for the benchmark (2.11) and the multistart (3.1).
