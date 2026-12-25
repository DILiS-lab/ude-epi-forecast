
# Waning Immunity Detection in Early Outbreak

For further details see [waning_experiment_design.md](waning_experiment_design.md).

**Claim tested:** do ode priors we have waning immunity ( process from $R -> S$ ) have an observable effect for early outbreak forecasting.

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
- **Size:** 4,480 runs in the pilot (20 starts), 22,400 in the full run (100 starts), plus half as
  many for the second opinion.

