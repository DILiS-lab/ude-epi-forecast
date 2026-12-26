
# Waning Immunity Detection in Early Outbreak

For further details see [waning_experiment_design.md](waning_experiment_design.md).

**Claim tested:** do ode priors we have waning immunity ( process from $R$ -> $S$ ) have an observable effect for early outbreak forecasting.

## Result

**We leave waning out of the benchmark for case data from a single wave.** Adding it to a model makes no difference on
COVID-19 (wave 1) and ebola, and makes the forecast worse on influenza, which was simulated with waning. It does help on
a synthetic curve with short immunity, once training goes well past the peak. We didn't test several waves, so there it should
stay in.

The decision rule we fixed beforehand is not fully met, because of one unfair comparison in the plan. With a fairer one,
added afterwards, it is. Details, tables and limits: [results.md](results.md).

![Main score against training cut-off, with and without waning](figures/fig2_scores.png)

Forecast error against training cut-off, with and without waning. Below the dotted line is better than repeating the
last training value.

## Setup

We train the same models with and without waning, from the same starts, and compare their forecasts.

- **Waning on or off:** an SIRS prior where the waning rate ω is trained, or held at almost 0 (an SIR model).
- **Models:** the prior alone, and UDEs where the network corrects infection or waning
  (`parameter_additive`, `process_perturbative`).
- **Datasets:** new cases per day for COVID-19 Germany (wave 1), ebola, and two synthetic curves as controls,
  one with waning and one without. Each has 7 training cut-offs.
- **Main score:** forecast MAE ÷ MAE of repeating the last training value. Below 1 is better than repeating it.
- **Loss:** MSE. As a second opinion, COVID and ebola are also trained with negative binomial noise, which gives
  uncertainty bands (`UQ=1`).
- **Size:** 4,480 runs in the pilot (20 starts), 33,600 in the full run (150 starts), plus half as
  many for the second opinion.

![New cases per day in the four datasets, with the 7 training cut-offs](figures/fig1_training_cutoffs.png)

New cases per day and the training cut-offs (dotted). The two synthetic curves differ only in waning. Every model
trains from day 0 up to its cut-off and forecasts the days after it: 12 days for COVID-19, 56 for the others. Made
by `plot_cutoffs.py`.
