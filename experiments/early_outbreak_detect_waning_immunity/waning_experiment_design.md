# Experiment design: can we drop waning immunity from the benchmark?

What we did and how to run it again. What came out is in [waning_results.md](waning_results.md).

## Question

The benchmark crosses priors, UDE constructions, training cut-offs and 11 datasets. SIRS is the only one of its priors with
waning. Dropping it saves about 0.9 million runs (12 UDE variants × 70 cut-offs × 11 datasets × 100 starts).

So we ask: does waning (R → S) improve the forecasts of the UDEs, within one wave of case counts? If it rarely helps, or it's
a tie, we drop it. Wastewater is not included. There, SIRS either stays in, or dropping it is stated as an assumption.

## The two versions of every model

SIRS splits a constant population N into S (susceptible), I (infectious) and R (immune):

| process | direction | people per day | kinetic parameter |
|---|---|---|---|
| infection | S → I | β S I / N | β: infections caused per infectious person per day |
| recovery | I → R | γ I | 1/γ: average infectious period in days |
| waning | R → S | ω R | 1/ω: average duration of immunity in days |

- **With waning:** ω is trained.
- **Without waning:** ω is held at almost 0 (at most 1e-9 per day, immune for over a million years), which makes the model an
  SIR model. We don't use exactly 0, because then the model would have one parameter fewer and get different starts.

The predicted new cases on day t are the infection flow β S I / N at time t.

## Models

| | network corrects | models |
|---|---|---|
| `pure_prior`, with and without waning | nothing, no network | 2 |
| `parameter_additive` and `process_perturbative`, with and without waning | infection | 4 |
| `parameter_additive` and `process_perturbative`, only with waning | waning | 2 |

The neural network NN(t) only sees time. What it changes depends on the construction:

| construction | infection | waning | how |
|---|---|---|---|
| `parameter_additive` | β | ω | shifted on a softplus scale, stays inside its bounds |
| `process_perturbative` | flow S → I | flow R → S | multiplied by exp(NN(t)), no upper bound |
| `parameter_perturbative` (extra run) | β | ω | shifted on a logit scale, stays inside its bounds |

Example with NN = 1: β = 0.24 becomes 0.55, 0.65 and 0.64. For a small rate such as ω = 0.001 the three are almost the same
(0.0026 to 0.0027).

**Left out:**

- `process_replacement`: with time as the only input, the replaced infection flow can't depend on waning, so both versions
  would tie by construction.
- `derivative_additive`: doesn't conserve N, so it could imitate waning by adding people to S.

## Datasets and training cut-offs

| dataset | data | made with waning? | cut-offs (day) | forecast |
|---|---|---|---|---|
| COVID-19 Germany, wave 1 (day 0 = 20 Feb 2020) | real, new cases per day | unknown | 12, 25, 37, 50, 62, 74, 87 | 12 days |
| Ebola | simulated, new cases per day | no (SEIR) | 56, 112, 168, 224, 280, 336, 392 | 56 days |
| Synthetic, with waning | simulated, new cases per day | yes (SIRS) | as ebola | 56 days |
| Synthetic, without waning | simulated, new cases per day | no (SIR) | as ebola | 56 days |
| Influenza | simulated, inpatients, weekly | yes (SEIRS) | 35, 70, 105, 140, 175, 210, 245 | 35 days |

![New cases per day with the 7 training cut-offs, without influenza](figures/fig1_training_cutoffs.png)

**Cut-offs.** Each series is split into 8 equal parts, and the 7 borders are the cut-offs (rounded for COVID-19; influenza has
one week left over). A model trains from day 0 up to its cut-off and forecasts the next part. The cut-offs don't depend on
where the peak is.

**Influenza needs a smaller population.** Only a share of the infected go to hospital, and a constant share looks the same to
the model as a smaller population. We used 1 million instead of 60 million, because it gave the most good fits in a small test
(37 of 64, against 4 of 64). For the same reason it doesn't matter whether the weekly values are totals or daily averages,
which `data/README.md` doesn't say.

## How the synthetic curves were made

`make_synthetic.py` solves SIRS with simbaML, without noise. The new cases on day t are the infection flow added up from t to
t + 1.

| | with waning | without waning |
|---|---|---|
| β, γ per day | 0.24, 0.2 | 0.24, 0.2 |
| ω per day | 1/180 | 0 |
| N, first infected | 1,000,000, 200 | 1,000,000, 200 |
| length | 449 days | 449 days |
| peak | 3,446 on day 144 | 3,006 on day 138 |
| last day | 586 | 0.2 |

- **Why two:** they differ only in ω. If waning wins on the first, we can detect it. If it also wins on the second, it only
  wins because ω is one more parameter.
- **Why N is small:** the wave then peaks earlier, and waning shows sooner. The control is meant to be easy, so it doesn't show
  that we would detect weak waning.
- **From about day 345 the cases rise again,** so the forecasts from days 336 and 392 reach into a second wave. The evidence
  for one wave comes from days 224 and 280.
- **Without waning, only cut-offs up to day 280 count,** because after that there are fewer than 10 cases a day.

simbaML isn't in the uv environment. We used the local copy next to this repo (commit `dba84d0`), from the repo root:

```bash
PYTHONPATH=../SimbaML-hydra_refactor uv run python experiments/early_outbreak_detect_waning_immunity/make_synthetic.py
```

## Starts

Every model gets 150 starts at every cut-off. A start is one draw of β, γ, ω and the first number of infected I(0), plus a
seed for the network weights. A model with waning and its partner without get the same β, γ, I(0) and seed, so we can compare
them start by start.

| | starts (log-uniform) | bounds in training | literature start range |
|---|---|---|---|
| β per day | 0.03 to **3** | 0.005 to 50 | 0.03 to 15 (15 is measles) |
| γ per day | 0.07 to 0.85 | 0.02 to 2 | the same |
| ω per day, with waning | **3e-4** to 1e-2 | 1e-6 to 5e-2 | 1e-5 to 1e-2 (1e-5 is immunity for 274 years, already SIR) |
| I(0) | 30 to 750 | 1 to 10 % of N | not in the review: first-day cases × 1 to 15 days infectious |

The literature ranges come from Umur's review,
[kinetic_parameter_ranges.md](../../documents/parameter_ranges/kinetic_parameter_ranges.md). We narrowed the two start ranges
in bold. Influenza uses the same I(0) range, although its first value is only 12.

Many starts fail. On ebola and the synthetic curves, starts with β/γ above 3 almost never fit. We kept the ranges anyway, since
choosing starts that fit the later curve would use knowledge of the future.

## Training

Adam for 6000 epochs without early stopping, MSE loss, with observations and time divided by their maximum in the training
window.

- **Why MSE:** in small tests no loss was clearly better. MSE mostly reflects the days with many cases, so we also report the
  error on the log scale.
- **Second opinion:** COVID-19 and ebola with negative binomial noise, which Swenja recommends for case counts (issue #82).
  3000 epochs of MSE, then 3000 with the noise model. Without the MSE part, more starts crashed. Only run with 20 starts.
- **Pilot:** a first run with 20 starts. It led to 150 starts, because ebola had only 3 to 6 good fits at some cut-offs, and to
  6000 epochs instead of 5000.

## Scores and decision rule

**Score:** MAE of the forecast ÷ MAE of persistence, which repeats the last training value. Below 1 the model beats
persistence. Both have the same unit, so the score has none.

**Good fit:** training R² of at least 0.8. Only starts where both versions fit are compared. This matters: on ebola at day 280,
predicting 0 cases scores 0.66 and would "beat" persistence.

**One comparison** is one model at one cut-off: the median over the starts of the score with waning minus the score without. More
than 0.05 better is a win for waning, more than 0.05 worse a loss, anything else a tie. With fewer than 5 starts where both fit,
there is no result ("too few fits"). Models whose network corrects waning have no version without it, so they are compared with
`pure_prior` without waning.

**We drop waning if:**

1. it wins at most 10 % of the valid comparisons on COVID-19 and ebola,
2. no model wins at most of the 4 cut-offs from day 224 on, on ebola,
3. it does win on the synthetic curve with waning from day 224 on. Otherwise we couldn't detect waning at all.

In addition, models with waning must not fit at least 10 percentage points more often, and waning shouldn't win on the curve
without waning. With fewer than 35 valid comparisons of 70 there is no conclusion. We report no p-values, because the starts
share the same data and neighbouring cut-offs overlap.

## Wastewater: a small test on Fulton

Does waning change the forecast on real wastewater data? We compare UDE(SEIR) with UDE(SEIRS) on influenza A in Fulton
(September 2022 to February 2023, 65 samples), only for `parameter_additive` with a network that corrects β. This test was added
after the main results, and is not part of the decision rule.

- **Model:** the wastewater setup of #69. The predicted concentration is ρ (E + I), with a trained shedding rate ρ.
- **ρ starts at 300 or at 10.** It decides how many people are infected: with γ = 0.208, about 1 % of the population have
  recovered by the end at ρ = 300, and about 35 % at ρ = 10. With only 1 % recovered, waning can't matter.
- **γ is fixed at 0.208 or trained,** because a long infectious period and waning both make the tail fall more slowly.
- **Runs:** 7 cut-offs (day 19, 37, 56, 74, 93, 112 and 130), 19-day forecasts and 50 starts, trained on the MSE of the
  logarithms.
- **Good fit:** training R² of at least 0.5 on the log scale, because single samples scatter a lot. Score, win, tie and loss are as
  above.

**How we read it,** decided before the runs: if waning wins at most cut-offs in all four settings, it matters on Fulton. If it
doesn't win in any of them, we see no benefit. If the settings disagree, Fulton can't tell us.

## Config settings

| setting | value | set in |
|---|---|---|
| Presets | `early_outbreak_waning_sirs`, second opinion: `early_outbreak_waning_sirs_uq` | `configs/presets/` |
| Priors | `sirs_literature`, `sirs_literature_no_waning`, `sirs_literature_correct_waning` | `configs/priors/` |
| Data | `covid_counts_max`, `ebola_cases_daily`, `waning_exp_sirs`, `waning_exp_sir`, `influ_inpatients` | `configs/data/` |
| Network size | `nn=standard`: 2 hidden layers of 64, tanh | `configs/nn/standard.yaml` |
| Network input | `nn_input_mode: time`, divided by the last training day | preset |
| Corrected quantity | mask `alpha_parameter` (β, γ, ω) or `alpha_process` (infection, waning, recovery) | prior |
| Prediction map | UDEs: `PredictFlow`, the corrected flow S → I. `pure_prior`: `PredictPriorFlow` | `configs/architecture/` |
| Learning rates | network 1e-3, kinetic parameters and I(0) 5e-2, decay 0.9995 per epoch | preset |
| Starts | Latin hypercube, `ode_init_seed: 0` | preset |
| Solver | Tsit5, rtol 1e-3, atol 1e-6 | `configs/solvers/tsit5.yaml` |

## Running it

`waning_immunity_run.sh` starts one Hydra sweep per dataset for each of the three priors. One Slurm job holds all starts of one
model at one cut-off, so the main run has 224 jobs and 33,600 runs. The options are explained at the top of the script, and
`DRY_RUN=1` only prints the commands. We ran it on Allegro, from the repo root:

```bash
N_STARTS=150 bash experiments/early_outbreak_detect_waning_immunity/waning_immunity_run.sh \
    hydra.launcher.timeout_min=240 "hydra.launcher.exclude='cmp[212-215]'"      # these nodes were broken
```

| run | settings in front | runs | results folder |
|---|---|---|---|
| Main run (code: `1308c17`) | `N_STARTS=150` | 33,600 | `2026-12-25_22-08-32` |
| Second opinion | `UQ=1` | 2,240 | `2026-12-25_21-42-15_uq` |
| Third UDE | `N_STARTS=150 UDES=parameter_perturbative` | 21,000, of which 8,400 repeat `pure_prior` | `2026-12-26_11-12-17` |
| Influenza | `N_STARTS=150 DATASETS=influenza` | 8,400 | `2026-12-26_12-30-32` |
| Third UDE on influenza | `N_STARTS=150 DATASETS=influenza UDES=parameter_perturbative` | 5,250, of which 2,100 repeat `pure_prior` | `2026-12-28_16-43-51` |

The results folders are in `multirun/early_outbreak_detect_waning_immunity/` on Allegro and are not in git. Runs that crashed or
hit the time limit count as failed fits. When all jobs are done:

```bash
# on Allegro: collects all runs in <results folder>/analysis
bash experiments/early_outbreak_detect_waning_immunity/waning_eval.sh <results folder>

# anywhere, with a copy of the analysis folder: tables and figures
A=multirun/early_outbreak_detect_waning_immunity/<results folder>/analysis
uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py compare $A
uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py figures $A
uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py forecasts $A     # figures/forecasts/
```

For every run except the main one, add `--out <folder>` to `compare`, and for the third UDE to `figures` too. Otherwise they
overwrite the tables and figures of the main run.

## Files in this folder

| file | what it does |
|---|---|
| `make_synthetic.py` | makes the two synthetic curves (`data/simbaml_synthetic/waning_exp_*.csv`) |
| `plot_cutoffs.py` | figure 1 |
| `waning_immunity_run.sh` | starts the runs |
| `waning_fulton_run.sh` | starts the wastewater test (preset `waning_fulton`, priors `seirs_fulton_waning`, `seirs_fulton_no_waning`) |
| `waning_eval.sh` | collects the finished runs |
| `analyze.py` | scores, decision rule, tables, figures 2 to 7, and `figures/forecasts/` (one per case dataset and model) |
| `influenza_population_check.py` | does the influenza result depend on the population? |
| `tables/`, `figures/` | what the scripts write |
