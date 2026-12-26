
# Waning Immunity Detection in Early Outbreak

For further details see [waning_experiment_design.md](waning_experiment_design.md).

- [results.md](results.md): all results, tables and limits
- [waning_experiment_design.md](waning_experiment_design.md): the plan, the reasons for it and the decision rule
- [Guidebook](../../documents/ude_repo_guidebook.pdf): the UDE constructions (sections 1.1 and 1.2), the SIR and SIRS models
  (2.3 and 2.4), the priors chosen for the benchmark (2.11) and the multistart (3.1)

**Claim tested:** do ode priors we have waning immunity ( process from $R$ -> $S$ ) have an observable effect for early outbreak forecasting.

## Result

**We can leave waning out of the benchmark for case data from a single wave.** Adding it to a model hardly
changes the typical forecast on COVID-19 (wave 1) and ebola. Single starts do change: from day 280 on, waning makes about
1 in 5 ebola forecasts clearly worse and 1 in 100 clearly better. On influenza, which was simulated with waning, it makes the
typical forecast worse. It does help on a synthetic curve with short immunity, once training goes well past the peak. We
didn't test several waves, so there it should stay in.

The decision rule we fixed beforehand is not fully met, because of one unfair comparison in the plan. With a fairer one,
added afterwards, it is. Details, tables and limits: [results.md](results.md).

![Main score against training cut-off, with and without waning](figures/fig2_scores.png)

Forecast error against training cut-off, with and without waning. Below the dotted line is better than
persistence, which repeats the last training value (see Setup).

## Setup

We train the same models with and without waning, from the same starts, and compare their forecasts.

- **Waning on or off:** an SIRS prior where the waning rate ω is trained, or held at almost 0 (an SIR model).
- **Models:** the prior alone, and UDEs where the network corrects infection or waning
  (`parameter_additive`, `process_perturbative`).
- **Datasets:** new cases per day for COVID-19 Germany (wave 1), ebola, and two synthetic curves as controls,
  one with waning and one without. Each has 7 training cut-offs.
- **Persistence:** the simplest forecast. It repeats the last training value for every day of the forecast. Example: with
  500 cases on the last training day, it predicts 500 for each day after it.
- **Main score:** MAE of the model's forecast ÷ MAE of persistence (MAE = mean absolute error, in cases per day). Below 1
  the model is better than persistence.
- **Why persistence:** it needs no model and no training, so a model that can't beat it adds nothing to the forecast.
  Dividing by it also puts all datasets on one scale: an error of 100 cases is large for COVID-19 at the start of the
  wave and small for ebola at its peak.
- **Loss:** MSE. As a second opinion, COVID and ebola are also trained with negative binomial noise, a noise model for
  case counts that also gives uncertainty bands. This is switched on with `UQ=1` (UQ = uncertainty quantification) in
  front of `waning_immunity_run.sh`.
- **Pilot and full run:** the pilot is a small first run with 20 starts per model and cut-off, to find problems before
  the full run with 150 starts.
- **Size:** 4,480 runs in the pilot and 33,600 in the full run. The second opinion was only run as a pilot (2,240 runs).
- **Extras, added after the main results:** influenza inpatients (8,400 runs) and a third UDE, `parameter_perturbative`
  (21,000 runs). They don't count towards the decision rule.

![New cases per day in the four datasets, with the 7 training cut-offs](figures/fig1_training_cutoffs.png)

New cases per day and the training cut-offs (dotted). The two synthetic curves differ only in waning. Every model
trains from day 0 up to its cut-off and forecasts the days after it: 12 days for COVID-19, 56 for the others. Made
by `plot_cutoffs.py`.
