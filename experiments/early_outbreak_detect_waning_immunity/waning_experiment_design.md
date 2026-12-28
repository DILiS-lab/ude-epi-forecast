# Experiment design: can we drop waning immunity from the benchmark?


## Question

The benchmark crosses priors, UDE constructions, correction targets, training cut-offs and 11 datasets.
The chosen priors are SIR, SIRS, SEIR, SEIAR and SEPIAR (guidebook, section 2.11), so SIRS is the only one
with waning. Dropping it saves about 0.9 million runs (12 UDE variants × 70 cut-offs × 11 datasets ×
100 starts).

This is a **screening** on case data: does adding waning (an R → S flow) to the ODE prior improve the
forecasts of the UDEs built on it? The comparison is **SIRS against SIR**, which differ only in waning.

**Scope: one wave.** The benchmark is about early epidemics, roughly the first wave, so the question is whether
waning matters within that wave.

The priors are defined in the guidebook (`documents/ude_repo_guidebook.pdf`, section numbers as on `main`,
2026-12-24):

| prior | guidebook section | label in the `.tex` |
|---|---|---|
| SIR | 2.3 | `sec:ode_sir` |
| SIRS | 2.4 | `sec:ode_sirs` |
| choice of priors for the benchmark | 2.11 | `sec:ode_selection` |

If waning rarely helps, SIRS is left out of the benchmark on case data, with a
tie, we drop.

The answer has to come from the UDEs. The best prior alone need not be the best prior inside a UDE, since
the network can be more useful with some priors than with others. `pure_prior` is only the reference
without a network.

### Blind benchmark

- The rule below is fixed before running.
- For simulated datasets, the generating model is not used in the setup or in the decision.
- Tuning and the choice of the best start use the training loss, never the forecast error.
- **Exception:** the two synthetic control curves. Their true answer is known, and the mini experiment used
  their forecast error to check that MSE can detect waning. They don't count towards the result on COVID and
  ebola (rules 1 and 2).

## Background

### The model

SIRS splits a constant population N into three compartments: S (susceptible), I (infectious) and
R (immune). People move between them through three processes, in people per day:

| flow | direction | formula | kinetic parameter |
|---|---|---|---|
| infection | S → I | β S I / N | β: infections caused per infectious person per day |
| recovery | I → R | γ I | 1/γ: average infectious period in days |
| waning | R → S | ω R | 1/ω: average duration of immunity in days |

    dS/dt = waning − infection
    dI/dt = infection − recovery
    dR/dt = recovery − waning

The three add up to 0, so N = S + I + R stays constant. With ω = 0 immunity is permanent and the model is
SIR. The question of this experiment is whether the waning process is worth keeping.

### From the model to new cases

The data are **new cases per day**: how many people were infected during that day. That is the infection
flow, added up over the day:

    new cases on day t = ∫ from t to t+1 of β S(s) I(s) / N ds

**In the synthetic data** the integral is solved as a fourth equation, together with S, I and R:

    d(cases_so_far)/dt = infection,    cases_so_far(0) = 0
    new cases on day t = cases_so_far(t+1) − cases_so_far(t)

Example, first days of the synthetic curve with waning:

| time t | S | I | R | `cases_so_far` | new cases on day t |
|---|---|---|---|---|---|
| 0 | 999,800 | 200 | 0 | 0 | 48.96 |
| 1 | 999,751 | 208 | 41 | 48.96 | 50.95 |
| 2 | 999,701 | 217 | 83 | 99.91 | 53.03 |

**Two quantities that are not new cases**

- **The drop in S.** Without waning it equals the new cases. With waning, people also return to S: on day
  168, S drops by 1,834 although there are 2,915 new cases.
- **I.** It counts everyone who is infectious at that moment, including people infected days earlier
  (about 15,500 on day 168).

**In the trained models** the prediction for day t is the infection flow at time t, not its integral over
the day. On the synthetic curve with waning the two differ by about 2 % or less. SIR and SIRS are treated
the same way, so the comparison is not affected.


## What to expect

Waning only moves people from R back to S, so its effect on one day's incidence is about R/N. The effect
builds up over time, because extra infections cause more infections.

Example: take one β(t) that reproduces the reported cases in an SIR model, switch on waning with
ω = 1/180 per day, and keep β(t) fixed. Change in incidence, for γ = 0.1 to 0.2 per day:

| dataset | cut-off 3 | cut-off 4 | cut-off 5 |
|---|---|---|---|
| ebola | +1.5 to 3 % | +9 to 16 % | +35 to 62 % |
| COVID wave 1 | about 0 % | below 0.1 % | below 0.1 % |

- **COVID and early ebola:** ties, whatever ω is.
- **Late ebola, synthetic curve with waning:** the real tests.
- **When the network corrects β:** β(t) can absorb waning inside the training window, so differences
  should show in the forecast more than in the fit.

## Datasets

| dataset | role | cut-offs (train_end) | horizon |
|---|---|---|---|
| COVID-19 Germany, wave 1 (`covid_counts_max`) | cases | 12, 25, 37, 50, 62, 74, 87 | 12 days |
| Ebola (`ebola_cases_daily`, PR #129) | cases | 56, 112, 168, 224, 280, 336, 392 | 56 days |
| Synthetic, waning on | positive control | as ebola | 56 days |
| Synthetic, waning off | negative control | as ebola | 56 days |

**Extra control, added after the main results:** influenza inpatients (`influ_inpatients`, weekly), cut-offs 35, 70,
105, 140, 175, 210, 245, horizon 35 days. It was chosen because it was simulated with waning, so it doesn't count
towards the decision rule. Inpatients are only a share of the infected, and a constant share is the same as a smaller
population. The model therefore gets 1 million people instead of 60 million: 37 of 64 test runs fitted, against 31
with 2 million and 4 with 60 million (training fit only, forecasts not looked at). The delay between infection and
admission is ignored.

There are 7 equally spaced cut-offs per dataset, an expanding window (`train_start: 0`), and a horizon of
one spacing.

Wastewater is not included, so the result says nothing about the benchmark's wastewater datasets. There,
SIRS either stays in, or dropping it is stated as an assumption.

### The synthetic curves

Two daily curves of new cases (S → I), one from an SIRS and one from an SIR model, without noise. They
differ only in ω. The equations, and how the new cases are calculated, are under Background.

| | waning on | waning off | why |
|---|---|---|---|
| β per day | 0.24 | 0.24 | β/γ = 1.2: each case infects 1.2 people at the start |
| γ per day | 0.2 | 0.2 | infectious for 5 days |
| ω per day | 1/180 | 0 | immune for 180 days on average, or for ever |
| N | 1,000,000 | 1,000,000 | constant, no births or deaths |
| I0 | 200 | 200 | S0 = 999,800, R0 = 0 |
| length | 449 days | 449 days | days 0 to 448: last cut-off 392 + horizon 56 |

**How to make them.** `make_synthetic.py` in this folder solves the equations with simbaML (`rtol=1e-8`,
since simbaML's default of 1e-3 is less exact). The simbaML code is in `../SimbaML-hydra_refactor`. It isn't
installed in the uv env, so the command sets `PYTHONPATH`. Run from the repo root:

```bash
PYTHONPATH=../SimbaML-hydra_refactor uv run python experiments/early_outbreak_detect_waning_immunity/make_synthetic.py
```

| file in `data/simbaml_synthetic/` | data config |
|---|---|
| `waning_exp_sirs.csv` (waning on) | `configs/data/waning_exp_sirs.yaml` |
| `waning_exp_sir.csv` (waning off) | `configs/data/waning_exp_sir.yaml` |

The columns are `new_infections` and `time_idx`. Days count from 0, as in the ebola file.

**Check after making them:**

| | waning on | waning off |
|---|---|---|
| day 0 | 49.0 | 49.0 |
| day 280 | 468 | 69 |
| peak | 3,446 on day 144 | 3,006 on day 138 |
| last day (448) | 586 | 0.2 |
| all cases | 471,641 (47 % of N) | 314,269 (31 % of N) |

With waning, "all cases" can count a person twice.


**New cases per day at each cut-off:**

| cut-off day | waning off | waning on |
|---|---|---|
| 56 | 434 | 436 |
| 112 | 2,348 | 2,478 |
| 168 | 2,225 | 2,915 |
| 224 | 472 | 1,074 |
| 280 | 69 | 468 |
| 336 | 9.6 | 339 |
| 392 | 1.3 | 385 |

**Why N is smaller than for ebola.** The control should be easy. With I0 kept at 200, a smaller N means a
larger share is infected at the start, so the peak comes earlier (day 144 instead of 216) and waning shows
earlier. Shrinking N and I0 together would change nothing, because the network sees cases divided by their
maximum. Extra cases from waning in the 56 days after a cut-off:

| cut-off day | N = 17,501,710 | N = 1,000,000 |
|---|---|---|
| 56 | 0 % | 3 % |
| 112 | 2 % | 16 % |
| 168 | 11 % | 58 % |
| 224 | 40 % | 235 % |
| 280 | 153 % | 1,191 % |

- **Limit:** passing this control shows that the experiment can detect clear waning. It doesn't show that
  it could detect weak waning in ebola.
- **The last two cut-offs with waning go beyond one wave.** Cases fall until about day 345 and then rise again, so
  the forecasts from 336 and 392 cover the start of a second wave. They still show that waning can be
  detected, but the evidence for a single wave comes from 224 and 280.
- **Waning off is judged on cut-offs up to 280.** After that there are fewer than 10 cases a day, so the
  MAE ratio is unreliable.

**Why two curves.** The true answer is known for both, and they differ only in ω, so any difference between
their results comes from waning.

| curve | expected result | what it rules out |
|---|---|---|
| waning on | waning wins at late cut-offs | the experiment can't detect waning at all |
| waning off | waning doesn't win | waning wins only because ω is an extra parameter |

Both are in the pilot and in the full run (1,120 and 5,600 runs per curve). If waning wins on the curve
without waning, wins on COVID and ebola can't be read as evidence for waning.

## Models

| | priors | constructions | models |
|---|---|---|---|
| no network (`pure_prior`) | SIR, SIRS | | 2 |
| network corrects infection (β, or the incidence flow) | SIR, SIRS | `parameter_additive`, `process_perturbative` | 4 |
| network corrects waning (ω, or the R → S flow) | SIRS | `parameter_additive`, `process_perturbative` | 2 |
| **total** | | | **8** |

The waning row is there because it is the one thing SIRS offers the network that SIR doesn't. The network
input is `time` in every UDE.

**Why these two constructions**

- `parameter_additive` adds to the kinetic parameter and keeps it inside its bounds. It can lift ω from almost zero.
- `process_perturbative` multiplies the flow by exp(network), with no upper bound. This gives waning its
  best chance to matter.

**Left out**

- `process_replacement`: with `time` as input, the replaced incidence depends on t only, so waning can't
  change the predicted cases and SIRS ties with SIR by construction. Replacing R → S makes the flow
  independent of R, so R could go below zero.
- `parameter_perturbative`: also multiplies the kinetic parameter, like `process_perturbative`, but inside the bounds.
  It is left out because of this similarity, which is not tested here. (Added later as an extra run, see
  [results.md](results.md).)
- `derivative_additive`: doesn't conserve N, so it could imitate waning by adding people to S.

### Model settings in the configs

The same in every run, unless the table says otherwise:

| setting | value | set in |
|---|---|---|
| Network size | `nn=standard`: 2 hidden layers of 64, tanh, no bias in the last layer | `configs/nn/standard.yaml` |
| Network input | `nn_input_mode: time`: only t, divided by the last training day. The network doesn't see S, I or R | preset |
| Network output | one number, which corrects one kinetic parameter or one flow | `configs/architecture/` |
| Prediction | new cases = the infection flow S → I (`pred_flow_index: 0`) | prior |
| Prediction map, UDEs | `PredictFlow`: the infection flow including the network's correction | `configs/architecture/` |
| Prediction map, `pure_prior` | `PredictPriorFlow`: the infection flow of the prior | `configs/architecture/pure_prior.yaml` |
| Solver | `solvers=tsit5`: Tsit5, rtol 1e-3, atol 1e-6 | `configs/solvers/tsit5.yaml` |

**What the network corrects** is set by a mask in the prior config, with a 1 for the corrected entry:

| construction | mask (order of the entries) | network on infection | network on waning |
|---|---|---|---|
| `parameter_additive`, `parameter_perturbative` | `alpha_parameter` (β, γ, ω) | [1, 0, 0]: β | [0, 0, 1]: ω |
| `process_perturbative` | `alpha_process` (infection, waning, recovery) | [1, 0, 0]: S → I | [0, 1, 0]: R → S |

Recovery (γ) is never corrected. The masks for infection are in `sirs_literature.yaml`, those for waning in
`sirs_literature_correct_waning.yaml`.

### Size

8 models × 4 datasets × 7 cut-offs:

| | starts | runs | Slurm jobs |
|---|---|---|---|
| Pilot | 20 | 4,480 | 224 |
| Full run | 150 | 33,600 | 224 |

The full run is about 4 % of what dropping SIRS would save. It was planned with 100 starts and raised to 150
after the pilot, because ebola at cut-offs 168 and 224 had only 3 to 6 good fits out of 20. Rough compute: 110 to
375 CPU-hours, from
about 13 CPU-seconds per UDE start on COVID (baselines experiment, PR #134) and a guess of 3 times that
for the longer series.

The pilot comes first, to find problems cheaply. Its forecast scores are not used to change the rule or
the settings.

### Paired starts

The SIR and SIRS arms use the same SIRS preset:

- **waning on:** ω trainable, literature range (`kinetic_parameter_ranges.yaml`): bounds 1e-6 to 5e-2,
  starts 3e-4 to 1e-2 per day, log-uniform (average immunity of 100 days to about 9 years). The table's
  lowest start, 1e-5 (274 years), covers lifelong immunity, which is already SIR.
- **waning off:** ω bounds 1e-12 to 1e-9 per day, so nobody returns to S in practice.

**Waning times with waning on.** 1/ω is the average time a recovered person stays immune:

| | ω per day | average immunity 1/ω |
|---|---|---|
| shortest allowed in training (upper bound) | 5e-2 | 20 days |
| shortest start | 1e-2 | 100 days |
| longest start | 3e-4 | 3,333 days (9 years) |
| longest allowed in training (lower bound) | 1e-6 | 1,000,000 days (about 2,700 years, no waning in practice) |

Compared with the length of the datasets. The last three columns show how many of the people who recover on
day 0 have lost their immunity by the last day, 1 − exp(−ω × length):

| dataset | length | 1/ω = 20 days | 1/ω = 100 days | 1/ω = 3,333 days |
|---|---|---|---|---|
| COVID-19 Germany, wave 1 | 100 days | 99 % | 63 % | 3 % |
| Ebola | 449 days | 100 % | 99 % | 13 % |
| Synthetic (true value 180 days, or no waning) | 449 days | 100 % | 99 % | 13 % |

These are upper limits, since most people recover later than day 0. The effect on new cases also depends on how
many people have recovered: in COVID wave 1 that is a very small part of the population.

**Where the ranges come from.** The bounds and start ranges of β, γ and ω come from Umur's literature review,
[kinetic_parameter_ranges.md](../../documents/parameter_ranges/kinetic_parameter_ranges.md). We narrowed two start ranges
and left the bounds as they are:

| | literature start range | used here | why |
|---|---|---|---|
| β | 0.03 to 15 per day | 0.03 to **3** | 15 comes from measles |
| ω, waning on | 1e-5 to 1e-2 per day | **3e-4** to 1e-2 | 1e-5 is immunity for 274 years, which is already SIR |

I0 is not in the review. Its range comes from the cases on the first day.

Start ranges of the other parameters, the same for both arms and all datasets (log-uniform):

| | starts | why |
|---|---|---|
| β | 0.03 to 3 per day | literature range, but its top value of 15 comes from measles |
| γ | 0.07 to 0.85 per day | literature range |
| I0 | 30 to 750 people | cases on the first day (33 for COVID, 49 for the others) × 1 to 15 days infectious |

S0 = N − I0 and R0 = 0. I0 is trainable, between 1 person and 10 % of N.

Both arms then have the same β, γ and I0 starts, and can be compared start by start. With a sepakinetic parameter SIR
preset, the Latin hypercube has one column fewer and the starts differ.

## Training

| setting | value |
|---|---|
| Starts | 150 Latin hypercube starts (pilot: 20), `ode_init_seed: 0`, `experiments.seed = ode_init.row` |
| Loss | MSE (`mse`), the same for every arm |
| Optimiser | Adam, exponential decay 0.9995, 6000 epochs, no early stopping |
| Learning kinetic parameters | network 1e-3, kinetic parameters and initial values 5e-2 (same as `per_group_lr_grouped`) |
| Scaling | max for observations and time, fitted on the training window |

**Why MSE.** Whether waning matters is a statement about the dynamics, so in theory the loss shouldn't
decide it. MSE needs no new code, and no loss was clearly better in our tests. Good fits (training
R² above 0.8) out of 20 starts, kinetic learning kinetic parameter 5e-2:

| test | MSE | `log_mse` | log-MSE, one-case floor |
|---|---|---|---|
| ebola, SIR, `pure_prior`, `train_end` 280, β starts 0.1 to 1 | 13 | 8 (12 crashed) | 14 |
| COVID, SIRS, `parameter_additive`, `train_end` 50 | 12 | 12 (2 crashed) | 14 |
| synthetic with waning, SIRS, `parameter_additive`, `train_end` 280 | 13 | not run | 12 |

The last two use the start ranges above.

**Limit.** In practice the loss still decides which errors count. MSE is dominated by the days with many
cases, and waning shows most in the tail, so a small effect in the tail can be missed. The log-scale
forecast error (below) and the synthetic curve with waning are there to catch this. On COVID with SEIR and
30 training days, Umur found more good fits with `log_mse` than with MSE (90 % against 59 % of 1,000
starts). Our tests don't show that gain, and we don't know why.

### Mini experiment on the synthetic curves (2026-12-25)

Question: can this setup, trained with MSE, detect waning at all? 20 paired starts, network on infection,
480 runs. Median paired difference in MAE ratio, waning on minus off (negative = waning helps, within
±0.05 = tie):

| model | with waning, day 280 | without waning, day 280 | with waning, day 168 | without waning, day 168 |
|---|---|---|---|---|
| `pure_prior` | −3.19 | +0.10 | −0.01 | +0.01 |
| `parameter_additive` | −0.81 | 0.00 | −0.01 | +0.02 |
| `process_perturbative` | −0.73 | +0.01 | 0.00 | +0.02 |

- Waning wins at day 280 on the curve that has it, and never on the curve without it. MSE stays.
- The network hides part of the effect: the gain is smaller with a network than without.
- Fitted ω of the good UDE fits: 0.005 to 0.008 at day 280 (true value 0.0056), 0.0001 to 0.026 at day 168.
- Comparing only the best-trained UDE of each arm at day 280 gives much smaller gaps (0.10 and 0.04).
- Limit: one noise-free curve with strong waning and two cut-offs. It doesn't show that weak waning in ebola
  would be found.

**Failed starts are accepted.** The 7 starts with R0 = β/γ of 4 or more failed in every group. The other 13
started with R0 below 1 and fitted, apart from one missed fit in 2 of the 24 groups. No start had an R0 between
1 and 4. The start ranges are not narrowed to avoid this: choosing starts because they fit the later curve
would use knowledge of the future, and β above 1 is realistic for some diseases. Both arms lose the same
starts, so the comparison stays fair.

### Second opinion with uncertainty (UQ)

The main result uses MSE on all four datasets, and the decision rule is applied to it. COVID and ebola are also
trained with a **negative binomial** noise model, as Swenja recommends for case counts (issue #82). This shows
whether the conclusion depends on the loss, and gives uncertainty bands.

| epochs | loss | trains |
|---|---|---|
| 1 to 3000 | MSE (warm-up) | the curve |
| 3001 to 6000 | negative binomial | the curve and the scatter around it (phi) |

At the switch, the optimiser and its learning kinetic parameters start again from the beginning.

Why the MSE warm-up: tests with SIRS and `parameter_additive`, 20 starts, good fits (R² above 0.8) / crashed:

| warm-up | COVID, `train_end` 50 | ebola, `train_end` 280 |
|---|---|---|
| `mse` | 12 / 0 | 9 / 0 |
| `poisson_nll` | 16 / 1 | 5 / 3 |
| `log_mse` (issue #82) | 12 / 4 | 1 / 13 |

The synthetic curves are left out: they have no noise, so phi ran to its upper limit in a test and the starts
became much slower.

## Scores

Per run:

- **Forecast MAE ÷ MAE of last-value persistence** (main score, below 1 beats persistence).
- Forecast error on the log scale, since the MAE mostly reflects days with many cases.
- Training R², on the raw and the log scale.
- Fitted ω.

**Failed runs are removed before any comparison**, and the failure kinetic parameter is reported per arm. The check
matters: on ebola at `train_end` 280, predicting zero cases gets an MAE ratio of 0.66 and so "beats"
persistence. A pair counts only if both starts fitted (see "Valid comparisons and fit kinetic parameters").

## Decision rule

**Final since 2026-12-25, before the pilot.** The 0.05 margin and the 10 % limit don't change after this. The part
on valid comparisons and fit kinetic parameters was added later the same day, after looking at the training fits of the first
pilot and before looking at any forecast scores.

One comparison = one dataset, construction, target and cut-off: the median over
paired starts of the MAE ratio with waning minus without.

- **Win** for waning: better by more than 0.05
- **Loss:** worse by more than 0.05
- **Tie:** in between

0.05 is measured in the MAE ratio, so it means 5 % of the persistence error. Example: if persistence is wrong by
100 cases a day, waning has to save more than 5 of them.

Models that correct waning have no matching SIR model. They are compared with the infection correction of the prior
without waning, under the same construction.

### Valid comparisons and fit kinetic parameters

A forecast only means something if the model fits the training data (training R² of at least 0.8), so the scores
use pairs where both starts fit. That alone can mislead. Example: SIRS fits 5 % of its starts and SIR 10 %. SIRS
could win on the few shared pairs although it usually doesn't fit at all. So:

- **A comparison is valid with at least 5 pairs where both starts fit.** Otherwise it is reported as "too few
  fits", and not as a tie.
- **Every result is reported with its fit counts:** both fit, only waning on, only waning off, neither.
- **A win is worded as** "better among the starts where both fit", with the number of pairs.
- **The fit kinetic parameter is a result of its own.** If waning on fits at least 10 percentage points more often than waning
  off on COVID or ebola, the forecast scores alone are not enough to drop it. If it fits less often, that counts
  against waning and is reported next to any wins. The kinetic parameter is taken over all starts and cut-offs, valid or
  not, of the models that exist with and without waning (`pure_prior` and the infection corrections).
- **Fewer than 35 valid comparisons of 70:** no conclusion.

Known from the first pilot: on COVID from cut-off 37 on, models with a constant β (`pure_prior`, and the network
correcting waning) have no good fits, because β has to fall after the contact ban. These are 15 comparisons.

### When to drop waning

**Drop R → S on case data if all three hold:**

1. Waning wins at most 10 % of the **valid** comparisons on COVID and ebola. There are 70 in total (`pure_prior`,
   2 infection and 2 waning corrections, × 7 cut-offs × 2 datasets). In the first pilot 15 of them had no fits
   with waning (below), which leaves at most 55, so at most 5 wins.
2. No construction and target wins consistently. Consistently = most of the late cut-offs (4–7) on ebola.
   COVID is expected to tie everywhere, so it can't be required to agree.
3. Waning does win on the synthetic curve with waning at late cut-offs. Otherwise the experiment can't
   detect waning, and gives no reason to drop it.

If a single combination wins consistently, only that one stays in the benchmark.

Wins are counted per construction and target, so one that works isn't hidden by the others. The synthetic
pair is a control and doesn't count towards 1 and 2; on the curve without waning, waning should not win
(cut-offs up to 280).

As a second view, the best UDE with waning is compared with the best UDE without it, both picked by
training loss.

No p-values: starts share the same data and neighbouring cut-offs overlap, so they aren't independent.
Report the win / tie / loss counts and the size of the differences.

## Figures (`analyze.py`)

- **Main:** MAE ratio against cut-off, one panel per dataset, with and without waning.
- **Win / tie / loss table** per construction and target.
- **Score against fitted ω**, one dot per start, coloured by start ω. If waning hurts, the MAE ratio rises
  with ω. This alone doesn't show that ω is the cause, since a poor β can give both a poor fit and a large ω.
- **Score against fixed ω** (extra, 2,400 runs): ω held at 0.001, 0.0056 and 0.033 by narrow bounds, with
  the waning-off arm as ω = 0. `pure_prior` with SIRS, on ebola and the synthetic curve with
  waning, cut-offs 4–7, 100 starts. The starts are the same, so here a slope does come from ω.
- **Start ω against fitted ω:** if the fits stay spread out, the data don't determine ω.
- **Fit counts** next to every comparison: both fit, only waning on, only waning off, neither.

## Files

```
configs/priors/kinetic_parameters/
    kinetic_parameter_ranges.yaml                  the literature table (Umur's review)
    beta.yaml, gamma.yaml, omega.yaml              bounds and start range of each, from the table
configs/priors/sirs_literature.yaml                SIRS prior: start ranges and I0
configs/priors/sirs_literature_no_waning.yaml      the same, ω held at almost 0
configs/priors/sirs_literature_correct_waning.yaml the same, the network corrects waning
configs/presets/early_outbreak_waning_sirs.yaml    training, multistart, Slurm
configs/presets/early_outbreak_waning_sirs_uq.yaml the same with negative binomial noise
configs/data/
    covid_counts_max.yaml                          COVID-19 Germany, wave 1
    ebola_cases_daily.yaml                         ebola (PR #129)
    waning_exp_sirs.yaml, waning_exp_sir.yaml      synthetic, waning on / off
    influ_inpatients.yaml                          influenza, extra control (PR #129)
configs/architecture/
    pure_prior.yaml                                no network
    parameter_additive.yaml                        UDE
    process_perturbative.yaml                      UDE
    parameter_perturbative.yaml                    UDE, extra run
configs/nn/standard.yaml                           size of the network
configs/noise/negative_binomial.yaml               noise model of the second opinion
experiments/early_outbreak_detect_waning_immunity/
    waning_experiment_design.md                    this file
    make_synthetic.py                              makes the two synthetic curves (simbaML)
    waning_immunity_run.sh                         launches the arms on allegro
    plot_cutoffs.py                                figure of the datasets and cut-offs (README)
    waning_eval.sh                                 submits missing summaries (aggregation) as Slurm jobs
    analyze.py                                     scores, decision rule, figures
    influenza_population_check.py                  does the influenza result depend on the population?
    README.md                                      setup and result in short
    results.md                                     all results, tables/ holds the full tables
```

### How to repeat the runs

Put the settings in front of `bash experiments/early_outbreak_detect_waning_immunity/waning_immunity_run.sh`:

| run | settings | results folder |
|---|---|---|
| Main run | `N_STARTS=150` | `2026-12-25_22-08-32` |
| Second opinion (pilot) | `UQ=1` | `2026-12-25_21-42-15_uq` |
| Extra: `parameter_perturbative` | `N_STARTS=150 UDES=parameter_perturbative` | `2026-12-26_11-12-17` |
| Extra: influenza | `N_STARTS=150 DATASETS=influenza` | `2026-12-26_12-30-32` |

The folders are in `multirun/early_outbreak_detect_waning_immunity/`, which is not in git. For the tables and figures,
run from the repo root, with `<results>` for the path of one of these folders:

```bash
# on the cluster: scores of all runs, writes <results>/analysis
uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py load <results>
# tables, then figures
uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py compare <results>/analysis
uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py figures <results>/analysis
```

For the second opinion and the extra runs, add `--out <folder>` to `compare`, and for `parameter_perturbative` to
`figures` too. Otherwise they overwrite the tables and figures of the main run.

### waning_immunity_run.sh

- Three launches per dataset, 12 in total, side by side: waning on (`sirs_literature`), waning off
  (`sirs_literature_no_waning`), and the network correcting waning (`sirs_literature_correct_waning`). They
  can't be one launch, because Hydra writes the table of starts once per launch, for one prior.
- Hydra sweeps the constructions and the 7 cut-offs. `ode_init.rows_per_job` = `ode_init.n_starts` (preset),
  so each Slurm job holds all starts of one construction and cut-off: 224 jobs.
- The script sets per dataset: `data`, cut-offs, horizon, and max scaling for ebola (its config has none).
- `UQ=1` runs the second opinion (112 jobs, results folder ends in `_uq`).
- `N_STARTS` (20 = pilot, 150 = full run), `DATASETS`, `UDES` (other constructions), `DRY_RUN=1` (only prints), and extra Hydra overrides
  after the script name.
- Results: `multirun/early_outbreak_detect_waning_immunity/<stamp>/<dataset>/<waning_on, waning_off or
  correct_waning>/`, with the output of each launch in a `.log` file next to its folder.

Base: `main` (has #125–#127) plus the ebola data from #129.

## Before the full run

1. Time one UDE job per dataset, then set the Slurm time limit.
2. Run the pilot. Check the failure kinetic parameter per arm: on COVID and ebola the loss and
   learning kinetic parameters were only tested at one cut-off each, and never with `process_perturbative`.
   Check with the training loss only:
   - A good fit is finished if its training R² rises by less than 0.01 over the last 500 epochs.
   - If more than 10 % of the good fits in any arm aren't finished: train both arms for longer, same learning
     kinetic parameters.
   - If an arm has fewer than 5 good fits out of 20: a small learning kinetic parameter test for that dataset, with the
     same kinetic parameters for both arms.

**Changed after the first pilot (2026-12-25).** The finished check used to be "the loss drops by less than 1 % over
the last 500 epochs", with 10,000 epochs as the remedy. In the pilot most COVID UDE fits missed it, although
their R² rose by only about 0.001 (median) in those epochs: a small loss can drop by 1 % without the fit
changing. The check now uses R², and training went from 5000 to 6000 epochs. Only the training side of the
pilot was used for this, no forecast scores.


- **Pilot and full run:** the pilot is a small first run with 20 starts per model and cut-off, to find problems before
  the full run with 150 starts. 4,480 runs in the pilot and 33,600 in the full run.
