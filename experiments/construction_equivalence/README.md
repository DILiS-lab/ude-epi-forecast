# Which UDE constructions are really different?

The benchmark needs constructions that are consistent and not equivalent, so that each one isolates something.
Derivative constructions are dropped. This experiment tests the four that are left.

**Status:** not run yet. The rule below was fixed on 27 December 2026, before the runs. Three things changed after a smoke test
(2 starts, 300 epochs):

- the scarlet fever cut-offs, because by day 112 the epidemic is over and every model forecasts 0
- the last step of the rule, which asked for 10 of 12 cells and could not be met once a few cells were too noisy
- the condition on fit rates, because in the Stage 1 COVID sweep of 27 November `parameter_additive` fitted 68 of 720 runs
  and `parameter_perturbative` 44

## What we expect

| pair | expected | reason |
|---|---|---|
| `parameter_perturbative` and `parameter_additive` | same | The base rate β is constant in time, so adding to it and multiplying it can produce the same β(t). |
| `parameter_perturbative` and `process_perturbative` | same | In SIR and SEIR, β appears in one process only, so correcting β and correcting that process is the same up to the bounds of β. Exception: Fulton, where the bounds are narrow. |
| `process_perturbative` and `process_replacement` | different | The replaced infection flow no longer depends on S and I, so nothing links the forecast to the epidemic. |

The first row is a real test: with the literature bounds for β (0.005 to 50 per day) the two links are different
functions. Example with β = 2 and network output 2: perturbative gives 11.8, additive gives 3.9. On Fulton, where
the bounds are narrow (0.198 to 0.457), the links agree to three decimals.

## Setup

Each start is run in all four constructions, with the same starting β, γ and initial state and the same network
weights. Only the construction changes.

| dataset | what it is | model | cut-offs (day) | forecast |
|---|---|---|---|---|
| COVID-19 Germany | real, new cases per day | SIR | 25, 37, 62 | 12 days |
| Fulton | real, influenza A in wastewater | SEIR | 45, 80, 110 | 28 days |
| Ebola | simulated (phase 0), new cases per day | SIR | 56, 112, 280 | 56 days |
| Scarlet fever | simulated (phase 0), weekly cases | SIR | 35, 49, 63 | 28 days |

- **Network:** corrects infection and sees time only. All other settings are those of the
  [waning immunity experiment](../early_outbreak_detect_waning_immunity/waning_experiment_design.md) (6000 epochs, MSE).
- **Fulton** follows `presets/ww_infA.yaml`: fixed σ and γ, prediction = shedding rate × (E + I), and a loss on the
  log scale. New here: no waning (ω = 0, so SEIR)
  and the start ranges, see `configs/priors/seir_fulton_multistart.yaml`.
- **Size:** 100 starts × 12 dataset and cut-off cells × 5 models = 6,000 runs in 60 Slurm jobs.

**The yardstick.** The fifth model is `parameter_perturbative` again, from the same starts but with other network weights.
It shows how much a forecast moves for a reason we don't care about. Two constructions that differ less than that can't
be told apart in practice.

## The rule

Only starts that fit in both models count: training R² of at least 0.8. For Fulton it is 0.5 on the log scale, because
the data are noisy.

For each pair and cell, two medians over the starts:

- **forecast distance:** mean gap between the two forecasts ÷ MAE of persistence (the forecast that repeats the last
  training value). Example: forecasts 30 cases apart, persistence off by 600 cases, distance 0.05.
- **score difference:** difference between the two scores, MAE ÷ MAE of persistence.

| verdict | condition |
|---|---|
| same | forecast distance at most the yardstick's (or 0.05, if that is larger), and score difference at most 0.05 |
| different | forecast distance more than twice that limit |
| unclear | anything else |
| not counted | fewer than 10 pairs that fit, or the yardstick's own score difference is above 0.05 |

A pair is **equivalent in practice** if at least 80 % of its counted cells are "same", and **different** if at least 80 % are
"different". At least 8 of the 12 cells have to count. Otherwise the pair is not settled.

"Equivalent" also needs similar **fit rates**: the share of all runs that fit differs by at most 10 percentage points.
Otherwise the result is "same forecasts, different fit rate".

`beta_factor` in the tables is extra and not part of the rule: the typical factor between the two infection rates β(t)
over the training window. 1 means that both constructions learned the same β(t).

## Limits

- **Practical equivalence only.** Runs can't prove that two constructions are the same. The argument for that is the maths in
  `documents/ude_named_constructions.tex`.
- **Only priors where β sits in one process.** With SIAR or SEIAR, correcting a parameter and correcting a process should
  come apart, and this experiment doesn't test that.
- **Network input is time only.** `process_replacement` could behave differently if the network saw S and I.
- **COVID-19 and ebola are not fully new.** The waning experiment already ran three of the constructions on them, and
  their median scores were close. The starts here are new. Fulton, scarlet fever and `process_replacement` are new.

## Run it

On allegro, from the branch `waning-experiment`, which has the phase 0 data:

```
allegro_script N_STARTS=5 experiments/construction_equivalence/run.sh    # pilot: do all jobs run? (too few starts for the rule)
allegro_script experiments/construction_equivalence/run.sh               # full run
```

Extra, for the fit rates at a high learning rate (SEIR on COVID-19, network learning rate 2e-2, 15 jobs):

```
allegro_script DATASETS=covid_seir experiments/construction_equivalence/run.sh
```

Tables and figures end up in `multirun/construction_equivalence/<stamp>/analysis/`.
