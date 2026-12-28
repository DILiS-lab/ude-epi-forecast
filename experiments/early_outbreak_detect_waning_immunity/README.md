# Waning Immunity Detection in Early Outbreak

## Abstract

One of our ODE priors, SIRS, has waning immunity: people who have recovered can lose their immunity and become susceptible again (R → S). We wanted to know whether waning immunity is detectable within a single wave, and whether it is beneficial
for forecasting accuracy. We are focused on robust behaviour, there can be particular special configurations where waning may beat no waning, but we are only concerned with average behaviour
and so our decision will be based on metrics like median forecast error.

We trained SIR versus SIRS and UDE(SIR) versus UDE(SIRS) models, and compared their forecasts, starting from seven different days of each epidemic.
The data were COVID-19 in Germany (wave 1), simulated ebola and influenza, and, as a small extra test, influenza A in the
wastewater of Fulton, USA (real data, with SEIR and SEIRS). Additionally we made two synthetic curves, one with SIRS and one with SIR, as a known truth control comparison.

On the synthetic curve with waning, the models with waning forecast clearly better once the wave is
well past its peak. On COVID-19 and ebola, waning hardly changes the typical forecast. On influenza it makes the forecast
worse, even though those data were simulated with waning. On the Fulton wastewater it didn't help either. So we leave SIRS out for case counts from a single wave.
We score each forecast as a whole, so waning could still help for shorter horizons.

| | with waning | without waning |
|---|---|---|
| ODE alone (`pure_prior`) | SIRS | SIR |
| UDE, network corrects infection | UDE(SIRS) | UDE(SIR) |
| UDE, network corrects waning | UDE(SIRS) | SIR (`pure_prior`), as SIR has no waning to correct |

Each row is one comparison. In every row, the two sides differ only in the waning flow (R → S). The UDEs are
`parameter_additive` and `process_perturbative`.


## Results
**How to read these graphs.** The top row is the data.
In order to have a scale independent measure, we divide the forecast error (MAE) of the model by the MAE of persistence, the
forecast that just repeats the last known value:

$$
\text{score} = \frac{\text{Model MAE}}{\text{Persistence MAE}}
$$

Each dot below is the median score of the models trained up to that day. Below 1 the model beats persistence. Where orange (with waning) and blue (without) lie on top of each other, waning makes no difference to the
median. Second row: `pure_prior`, the ODE alone. Third row: a UDE whose neural network corrects the infection rate β. Bottom
row: a UDE whose neural network corrects the waning rate ω, compared with `pure_prior` without waning. Both UDEs are
`parameter_additive`.


![Data and forecast error at each training cut-off, with and without waning](figures/fig2_scores.png)

**Does waning win or lose?** The same model with and without waning, at each of the 7 [training cut-offs](figures/fig1_training_cutoffs.png).
Waning wins or loses if the median difference between the two scores is larger than 0.05:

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

"Both UDEs" are `parameter_additive` and `process_perturbative`, with a network that corrects infection. "–" means too few runs
fit the training data. [waning_results.md](waning_results.md) has the same table for the models whose network corrects waning, and
the Fulton results.



## What the forecasts look like

Here we show a simple example of what the `parameter_additive` UDE forecasts look like for COVID-19 and simulated influenza. The
network corrects β. See [waning_results.md](waning_results.md#figures) for the other models and ebola.

Each colour is one training cut-off. The line is the median forecast, the bands are the middle 50 % and 90 % of the runs. UDE(SIR)
is on top, UDE(SIRS) below.

**Which runs are included.** Only the runs that fit the training data well (training R² ≥ 0.8). The 50 % and 90 % bands use the
same runs, and "x of 150 fit well" above each forecast tells you how many that is. UDE(SIR) and UDE(SIRS) are filtered separately, so the
two panels can contain different starts. The score plots are stricter: they only use starts that fit well both with and
without waning. That way both medians come from the same starts, and a difference between them comes from waning and not from which
starts happened to fit. How often only one of the two fits is counted separately, in the
[tables](tables/comparisons_vs_pure_prior.csv).

**COVID-19:** the two look the same.

![COVID-19: forecasts of UDE(SIR) and UDE(SIRS) from each training cut-off](figures/forecasts/covid_parameter_additive_infection.png)

**Influenza (simulated):** with waning, the forecasts from days 105 and 140 come down too slowly.

![Influenza: forecasts of UDE(SIR) and UDE(SIRS) from each training cut-off](figures/forecasts/influenza_parameter_additive_infection.png)

## Where to find what

- [waning_experiment_design.md](waning_experiment_design.md): what we did. Models, data, cut-offs, configs, and how to run it
  again.
- [waning_results.md](waning_results.md): what came out. Tables, forecast plots and limits.
- [Guidebook](../../documents/ude_repo_guidebook.pdf): the UDE constructions (sections 1.1 and 1.2), the SIR and SIRS models
  (2.3 and 2.4), the priors chosen for the benchmark (2.11) and the multistart (3.1).

## Files in this folder

| file | what it does |
|---|---|
| `make_synthetic.py` | makes the two synthetic curves (`data/simbaml_synthetic/waning_exp_*.csv`) |
| `plot_cutoffs.py` | figure 1 |
| `waning_immunity_run.sh` | starts the runs |
| `waning_fulton_run.sh` | starts the wastewater test (preset `waning_fulton`, priors `seirs_fulton_waning`, `seirs_fulton_no_waning`) |
| `waning_eval.sh` | collects the finished runs |
| `analyze.py` | scores, decision rule, tables, figures 2 to 7, and `figures/forecasts/` (one per case dataset and model) |
| `plot_fit_histograms.py` | figure 8, the training R² of all runs |
| `influenza_population_check.py` | does the influenza result depend on the population? |
| `tables/`, `figures/` | what the scripts write |
