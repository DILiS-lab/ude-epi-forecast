# Experiment design: TODO title

What we did and how to run it again. What came out is in [results.md](results.md).

## Question

TODO What we want to know, and what we need the answer for.

## What we compare

TODO What differs between the variants. Everything else is the same.

| variant | config | what it does |
|---|---|---|
| `standard` | TODO | TODO |
| `curriculum` | TODO | TODO |

*For a scan, list the settings and their values instead, and the number of combinations.*

## Models

TODO Which models, and what the network corrects in each.

## Datasets and training cut-offs

| dataset | data | cut-offs (day) | forecast |
|---|---|---|---|
| COVID-19 Germany, wave 1 (day 0 = 20 Feb 2020) | real, new cases per day | 25, 50, 74 | 12 days |
| Synthetic SEIR | simulated, new cases per day | 25, 50, 74 | 12 days |

A model trains from day 0 up to its cut-off and forecasts the days after it. TODO why these datasets and cut-offs.

## Starts

Every model gets TODO starts at every cut-off. A start is one draw of the kinetic parameters and the first number of infected,
plus a seed for the network weights. All variants get the same starts, so we can compare them start by start.

| | starts | bounds in training | source of the range |
|---|---|---|---|
| β per day | TODO | TODO | TODO |
| γ per day | TODO | TODO | TODO |

## Training

TODO Optimiser, epochs, loss and scaling, and why.

## What we measure

- **Good fit:** training R² of at least 0.8. The share of good fits shows how reliably a variant trains.
- **Score:** Mean Absolute Error (MAE) of the forecast ÷ MAE of persistence, which repeats the last training value. Below 1 the
  model beats persistence. Only good fits are scored.
- TODO other measures, e.g. training time or the learned correction

## What we expect, or how we decide (optional)

*Delete this section if the experiment is exploratory. If a choice depends on it, say which result leads to which choice.*

## Config settings

| setting | value | set in |
|---|---|---|
| Preset | TODO | `configs/presets/` |
| Priors | TODO | `configs/priors/` |
| Data | TODO | `configs/data/` |
| Network size | TODO `nn=standard`: 2 hidden layers of 64, tanh | `configs/nn/` |
| Network input | TODO `nn_input_mode: time` | preset |
| Corrected quantity | TODO | prior |
| Prediction map | TODO | `configs/architecture/` |
| Learning rates | TODO | preset |
| Solver | TODO | `configs/solvers/` |

## Running it

`run.sh` starts one Hydra sweep per dataset and variant. One Slurm job holds all starts of one model at one cut-off. The options
are explained at the top of the script.

| run | settings in front | runs | results folder | code (commit) |
|---|---|---|---|---|
| Main run | `N_STARTS=TODO` | TODO | TODO stamp | TODO |

The results folders are in `multirun/<this folder>/` on the cluster and are not in git. `run.sh` collects all runs in
`<results folder>/analysis`. Then, anywhere with a copy of that folder:

```bash
A=multirun/TODO/<results folder>/analysis
uv run python experiments/TODO/analyze.py tables $A
uv run python experiments/TODO/analyze.py figures $A
```

## Files in this folder

| file | what it does |
|---|---|
| `run.sh` | starts the runs |
| `eval.sh` | collects the finished runs (`run.sh` calls it) |
| `analyze.py` | scores, tables, figures |
| `tables/`, `figures/` | what `analyze.py` writes |
