# Baselines

**Question (issue #1):** how do the UDE's forecasts compare with models that know nothing about epidemics? Two baselines: persistence (the forecast is the last observation, flat) and an LSTM ensemble, trained with MSE and with two of the UDE's observation models (negative binomial, log-normal). The reference is the log-normal UDE ensemble of the deep-ensembles experiment, rerun here.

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
nohup bash experiments/baselines/run.sh > logs/baselines.log 2>&1 &
```

Each ensemble job trains 125 members on 8 CPUs (8 jobs per arm), with 15 min and 3G per job. That is enough for both models: an LSTM member takes 5–8 s, so an LSTM job about 2–3 minutes, and a UDE job about 3.5 minutes (deep-ensembles runs). Results go to `multirun/baselines/<stamp>/<arm>/`.

## Results

Run on allegro on 2026-12-16 (`multirun/baselines/2026-12-16_baselines`, commit `61195dc`): every member of every arm completed. With 125 members per job on 8 CPUs the LSTM arms took about 4 minutes and the UDE arm 8, queueing included. Analysis: `uv run python experiments/baselines/analyze.py` (method in its docstring), which writes `summary.csv`, `horizon.csv`, `results_<arm>.csv` and `figures/`.

**Members.** Two member sets per arm: *selected* (training MSE < 1e-2 in max-scaled units, the deep-ensembles rule) and *all*. They differ only for the UDE (970 of 1000 selected). Every LSTM member passes the rule, because its training MSE is one step ahead with teacher forcing and close to 0, so it does not separate good from bad LSTM members.

**Scores (forecast days 31–99, lower is better):**

| ensemble                       | M    | WIS  | CRPS | MAE of mean | rel. RMSE of mean | coverage 50 % | coverage 90 % |
| ------------------------------ | ---- | ---- | ---- | ----------- | ----------------- | ------------- | ------------- |
| persistence                    | 1    | 2465 | 2465 | 2465        | 1.53              | 0             | 0             |
| LSTM, MSE                      | 1000 | 1538 | 1731 | 2300        | 1.43              | 0.35          | 0.84          |
| LSTM, negative binomial        | 1000 | 1664 | 1876 | 2761        | 1.66              | 0.28          | 0.78          |
| LSTM, log-normal               | 1000 | 1597 | 1793 | 2643        | 1.58              | 0.26          | 0.88          |
| UDE, log-normal (selected)     | 970  | 404  | 431  | 1419        | 1.10              | 0.77          | 1.00          |
| UDE, log-normal (all)          | 1000 | 415  | 435  | 1485        | 1.14              | 0.83          | 1.00          |

WIS, CRPS and MAE are in cases per day. Rel. RMSE is RMSE / mean of the data, as the pipeline's `forecast/rel_rmse`. Persistence is a point forecast, so its WIS and CRPS equal its absolute error.

![scores](figures/fig3_scores.png)

**The UDE forecasts much better than both baselines in distribution:** WIS 404, against 1538–1664 for the LSTM arms and 2465 for persistence. Selected or all members makes little difference (404 vs 415).

**The LSTM is no better than persistence as a point forecast.**
- Its ensemble mean has a rel. RMSE of 1.43–1.66, against 1.53 for persistence.
- Its members' median rel. RMSE is 1.67–1.81, against 0.55 for the UDE's selected members (fig. 4).
- Only its spread, which covers the data more often than a single line can, gives it a lower WIS than persistence.

![member errors](figures/fig4_member_errors.png)

**The LSTM rollouts break down right after the training window.** Every member fits days 0–30 almost exactly, then drops towards 0 within a few days and oscillates (fig. 1). Two possible causes, neither tested:
- The time input: in training it only saw t ≤ 1 (day 30 / t_scale 30), and the forecast asks for t up to 3.3.
- Teacher forcing: it trains one step ahead on observed inputs, but forecasts 69 steps on its own predictions (exposure bias).

![members](figures/fig1_members.png)

**The UDE ensemble mean is pulled up by a few members.** Its median selected member has a rel. RMSE of 0.55, but its ensemble mean 1.10. 26 selected starts fit the training window well but overshoot the forecast (rel. RMSE above 5, up to 427), and they bend the mean upwards after day 60 (figs. 1, 2). The mixture median and the WIS are robust to them.

**The intervals are too narrow for the LSTM, too wide for the UDE.**
- LSTM: the 50 % intervals cover the data on 26–35 % of the forecast days. Their spread comes almost only from the members' disagreement: the learned noise is small, because the one-step-ahead fit is nearly exact (log-normal s ≈ 0.05, against the UDE's 0.23).
- UDE: its 50 % interval covers 77 % of the days and its 90 % interval all of them.

![intervals](figures/fig2_intervals.png)

**Persistence wins the first two weeks.** The data stay near the day-30 level until about day 45. Averaged over leads 1–7 and 8–14, persistence's absolute error is about 290 cases/day, against 485 and 1245 for the UDE and 4059 and 2722 for the MSE LSTM. From lead 15 on it falls behind both (leads 15–28: persistence 1729, UDE 551, MSE LSTM 1127). The UDE's WIS stays about 300 cases/day from lead 20 to 69 (fig. 5).

![horizon](figures/fig5_horizon.png)
