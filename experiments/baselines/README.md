# Baselines

**Question (issue #1):** how do the UDE's forecasts compare with models that know nothing about epidemics? Two baselines: persistence (the forecast is the last observation, flat) and an LSTM ensemble, the LSTM trained with the same observation models as the UDE. The reference is the log-normal UDE ensemble of the deep-ensembles experiment, rerun here.

## Setup

The same data, split and training budget as the deep-ensembles experiment.

|          |     |
| -------- | --- |
| Data     | COVID-19 Germany, first wave (`data=covid_counts_max`), 100 days of daily new cases, peak on day 25. Max scaling, fitted on the training window only. |
| Split    | train on days 0–30, forecast days 31–99. |
| Members  | 1000 per ensemble arm. LSTM: `ode_init=multistart_seeds`, the members differ only in their initial weights (seed = row). UDE: 1000 Latin hypercube starts (`ode_init_seed: 0`, the same table as the earlier experiments). |
| Training | 5000 epochs, no early stopping. Adam with exponential decay 0.9995 per epoch. Learning rates: network (LSTM or UDE correction) 1e-3; UDE kinetic parameters and initial values 5e-2; noise parameters 1e-2. |

### Models

- **Persistence** (`architecture=persistence`, `src/models/baselines/persistence.py`): the forecast is the day-30 observation on every forecast day. In sample, each day is predicted by the day before. Nothing is trained or random: one run.
- **LSTM** (`architecture=lstm`, `src/models/baselines/lstm.py`):
  - Architecture: two stacked LSTM layers of 32 units, then a linear readout through softplus, so the mean is always positive (12,833 parameters).
  - Inputs: the previous day's observation (scaled) and the model time of the day predicted.
  - Training is one step ahead with teacher forcing: every training day sees the observed day before; day 0 is predicted by itself.
  - The forecast rolls out from day 30 on its own predicted mean; the observation model adds the spread around it.
- **UDE** (`architecture=parameter_additive`): the `grouped` arm of [`per_group_learning_rates`](../per_group_learning_rates/README.md). SEIR prior, the network corrects `beta` as a function of time, and the prediction is the S→E flow.

### Arms

| arm                      | preset                             | model       | observation model p(y \| μ)   | loss      |
| ------------------------ | ---------------------------------- | ----------- | ----------------------------- | --------- |
| `persistence`            | `baselines_persistence`            | persistence | none (point prediction)       | – (in-sample MSE recorded) |
| `lstm_mse`               | `baselines_lstm_mse`               | LSTM        | none (point prediction)       | MSE       |
| `lstm_gaussian`          | `baselines_lstm_gaussian`          | LSTM        | N(μ, σ²)                      | `obs_nll` |
| `lstm_gaussian_hetero`   | `baselines_lstm_gaussian_hetero`   | LSTM        | N(μ, σ(μ)²), σ = softplus(MLP(μ)) | `obs_nll` |
| `lstm_negative_binomial` | `baselines_lstm_negative_binomial` | LSTM        | NB2 with mean μ, on counts    | `obs_nll` |
| `lstm_log_normal`        | `baselines_lstm_log_normal`        | LSTM        | log y ~ N(log μ − s²/2, s²)   | `obs_nll` |
| `ude_log_normal`         | `baselines_ude_log_normal`         | UDE         | log y ~ N(log μ − s²/2, s²)   | `obs_nll` |

The observation models and their starting values are those of `configs/noise/` (code: `src/models/model_utils/observation_models.py`), the same as in the deep-ensembles experiment (branch `deep-ensembles-on-perf`).

Things to keep in mind:
- **Day 0 counts in the LSTM's loss with a zero residual.** It adds nothing to the network's gradient. With an observation model, it still enters the NLL of the noise parameters (1 of 31 training days).
- **Teacher forcing trains one step ahead, but the forecast is 69 steps of the model's own predictions.** In a local test (one member, MSE, 2000 epochs), the member fitted the training window almost exactly, and its rollout oscillated around the decline.

## Running

On allegro, after `./scripts/sync_allegro.sh` from the Mac:

```bash
# time the LSTM first (its cost per member is not measured yet)
ARMS="lstm_mse lstm_log_normal" bash experiments/baselines/run.sh ode_init.n_starts=32
# then everything
nohup bash experiments/baselines/run.sh > logs/baselines.log 2>&1 &
```

Each ensemble job trains 125 members on 8 CPUs (8 jobs per arm), with 15 min and 3G per job, the UDE's values from the deep-ensembles runs. Set `TIMEOUT_MIN` / `MEM` for the LSTM arms from the timing run's `chunk_<job>/chunk_info.json`. Results go to `multirun/baselines/<stamp>/<arm>/`.

## Results

To come: `analyze.py` is written once the results are in.
