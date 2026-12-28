
# Waning Immunity Detection in Early Outbreak


- [results.md](results.md): all results and tables.
- [waning_experiment_design.md](waning_experiment_design.md): the coding plan, choices made, and the decision rule for whether to keep waning immunity.
- [Guidebook](../../documents/ude_repo_guidebook.pdf): the UDE constructions (sections 1.1 and 1.2), the SIR and SIRS models
  (2.3 and 2.4), the priors chosen for the benchmark (2.11) and the multistart (3.1)

**Claim tested:** do ode priors which have waning immunity ( process from $R$ -> $S$ ) have an observable effect for early outbreak (approximately one wave) forecasting of epidemic behaviour (case counts).

**Short answer:** for one wave of case counts, waning immunity doesn't improve the typical forecast, so we can leave it out
(see [Result](#result)).

## Setup

We train UDE models with and without waning, from the same starts, and compare their forecasts. The two models of a pair
have the same data, the same training cut-off and the same start. A **start** is one set of initial values: β, γ and the
first number of infected people I0, plus the random seed for the network weights. Every model gets 150 starts at every
cut-off.

### Models

All models are built on the SIRS ode prior, with three processes:

| process | flow (people per day) | kinetic parameter |
|---|---|---|
| infection, S → I | β S I / N | β |
| recovery, I → R | γ I | γ |
| waning immunity, R → S | ω R | ω |

- **With waning:** ω is trained.
- **Without waning:** ω is held at almost 0, at most 1e-9 per day. That is immunity for more than a million years, so the
  model behaves like an SIR model. It isn't exactly 0 so that both versions have the same parameters and can get the same
  starts.

In a UDE, a neural network of time, NN(t), corrects one part of the prior:

| model | network corrects infection | network corrects waning |
|---|---|---|
| `pure_prior` | no network | no network |
| `parameter_additive` | β, by adding NN(t) | ω, by adding NN(t) |
| `process_perturbative` | the flow S → I, multiplied by exp(NN(t)) | the flow R → S, multiplied by exp(NN(t)) |
| `parameter_perturbative` (extra) | β, by a factor | ω, by a factor |

So **"corrects infection"** means that the network changes β over time. In `process_perturbative` it multiplies the whole flow
β S I / N, which is the same as multiplying β. The two parameter UDEs keep β and ω inside their bounds.

### Datasets and training cut-offs

| dataset | data | made with waning? | cut-offs (day) | forecast |
|---|---|---|---|---|
| COVID-19 (DE wave 1) | real, new cases per day | unknown | 12, 25, 37, 50, 62, 74, 87 | 12 days |
| Ebola | simulated, new cases per day | no (SEIR) | 56, 112, 168, 224, 280, 336, 392 | 56 days |
| Synthetic (control) | simulated, new cases per day | yes (SIRS) | as ebola | 56 days |
| Synthetic (control) | simulated, new cases per day | no (SIR) | as ebola | 56 days |
| Influenza | simulated, new inpatients per week | yes (SEIRS) | 35, 70, 105, 140, 175, 210, 245 | 35 days |

**How the cut-offs were selected:** each series is split into 8 parts of equal length, and the 7 borders between them are the
cut-offs. A model trains from day 0 up to its cut-off and forecasts the next part. The cut-offs don't depend on where the
peak is, so they cover the rise, the peak and the decline.

![New cases per day in the four datasets, with the 7 training cut-offs](figures/fig1_training_cutoffs.png)

New cases per day and the training cut-offs (dotted). The two synthetic curves differ only in waning. Made by
`plot_cutoffs.py`.

### Score

- **MAE:** mean absolute error over the forecast window, in cases per day (influenza: per week).
- **Persistence:** the simplest forecast. It repeats the last training value for every day of the forecast window.
- **Main score:** MAE of the model's forecast ÷ MAE of persistence. Both have the same unit, so the score has none and can be
  compared between datasets. Below 1 the model is better than persistence.
- **Clear difference:** the scores with and without waning differ by more than 0.05.
- **Good fit:** a training R² of at least 0.8. Only pairs where both models fit are compared.

### Training

- **Loss:** MSE. As a second opinion, COVID and ebola are also trained with negative binomial noise, as a noise model that
  gives uncertainty bands.
- **Size:** 33,600 runs in the full run and 2,240 in the second opinion (20 starts).
- **Extra runs:** influenza inpatients (8,400 runs) and a third UDE, `parameter_perturbative`
  (21,000 runs). They point the same way as the main results.

## Result

**We can leave waning out of the benchmark for case data from a single wave.** Adding it to a model hardly
changes the average forecast behaviour on COVID-19 (wave 1 DE) and simulated ebola.
Single starts do change: from day 280 on, waning makes about
1 in 5 ebola forecasts clearly worse and 1 in 100 clearly better.
On influenza, which was simulated with waning, it makes the typical forecast worse.
It does help on a synthetic curve with short immunity, once training goes well past the peak. We
didn't test several waves, so there it should stay in.

Details, tables, limits and the decision rule: [results.md](results.md).

![Data and main score against training cut-off, with and without waning](figures/fig2_scores.png)

Top row: the data. Below: the main score at each training cut-off, with and without waning, for the prior alone and for
`parameter_additive` with the network on β. Each dot scores the forecast from that cut-off to the next dotted line. Below the
horizontal line is better than persistence. Line: median, band: middle 50 % of the starts.
