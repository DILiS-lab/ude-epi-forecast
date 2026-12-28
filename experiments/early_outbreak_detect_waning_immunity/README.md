
# Waning Immunity Detection in Early Outbreak


- [results.md](results.md): all results and tables.
- [waning_experiment_design.md](waning_experiment_design.md): the coding plan, choices made, and the decision rule for whether to keep waning immunity.
- [Guidebook](../../documents/ude_repo_guidebook.pdf): the UDE constructions (sections 1.1 and 1.2), the SIR and SIRS models
  (2.3 and 2.4), the priors chosen for the benchmark (2.11) and the multistart (3.1)

**Claim tested:** do ode priors which have waning immunity ( process from $R$ -> $S$ ) have an observable effect for early outbreak (approximately one wave) forecasting of epidemic behaviour (case counts).

## Result

**We can leave waning out of the benchmark for case data from a single wave.** Adding it to a model hardly
changes the average forecast behaviour on COVID-19 (wave 1 DE) and simulated ebola.
Single starts do change: from day 280 on, waning makes about
1 in 5 ebola forecasts clearly worse and 1 in 100 clearly better.
On influenza, which was simulated with waning, it makes the typical forecast worse.
It does help on a synthetic curve with short immunity, once training goes well past the peak. We
didn't test several waves, so there it should stay in.

The decision rule we fixed beforehand is not fully met, because of one unfair comparison in the plan. With a fairer one,
added afterwards, it is. Details, tables and limits: [results.md](results.md).

![Main score against training cut-off, with and without waning](figures/fig2_scores.png)

Forecast error against training cut-off, with and without waning. Below the dotted line is better than
persistence, which repeats the last training value (see Setup).

## Setup

We train UDE models with and without waning, from the same starts, and compare their forecasts.

- **Waning on or off:** an SIRS ode prior where the waning rate ω is trained, or held at almost 0 (an SIR model).
- **Models:** the ode prior SIRS() alone, and UDEs where the network corrects infection or waning
  (`parameter_additive`, `process_perturbative`).
- **Datasets:** new cases per day for COVID-19 (DE wave 1), ebola, and two synthetic (SIR, SIRS) as controls,
  Each has 7 training cut-offs.
- **Persistence:** the simplest forecast. It repeats the last training value for every day of the forecast window.
  Dividing by it also puts all datasets on one scale.
- **Main score:** MAE of the model's forecast ÷ MAE of persistence. Below 1
  the model is better than persistence.
- **Loss:** MSE. As a second opinion, COVID and ebola are also trained with negative binomial noise, as a  noise model that gives uncertainty bands.
- **Multistart:** 150 starts.
- **Size:**  33,600 in the full run. The second opinion was (2,240 runs).
- **Extras, added after the main results:** influenza inpatients (8,400 runs) and a third UDE, `parameter_perturbative`
  (21,000 runs). They don't count towards the decision rule.

![New cases per day in the four datasets, with the 7 training cut-offs](figures/fig1_training_cutoffs.png)

New cases per day and the training cut-offs (dotted). The two synthetic curves differ only in waning. Every model
trains from day 0 up to its cut-off and forecasts the days after it: 12 days for COVID-19, 56 for the others. Made
by `plot_cutoffs.py`.
