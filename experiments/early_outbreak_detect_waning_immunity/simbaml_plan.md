# simbaML plan: the two synthetic curves

Goal: two noise-free daily case curves that differ only in waning. Why we need both:
`waning_experiment_design.md`, "Synthetic pair".

## What you need

| | |
|---|---|
| simbaML code | `../SimbaML-hydra_refactor` (not installed in the uv env, so the command sets `PYTHONPATH`) |
| Python | the repo's uv env (it has the numpy, scipy and pandas that simbaML needs) |
| Script | `make_synthetic.py` in this folder |
| Output | `data/simbaml_synthetic/waning_exp_sirs.csv`, `waning_exp_sir.csv` |

## Numbers

**Population and start, same for both**

| | value | why |
|---|---|---|
| N | 1,000,000 | smaller than ebola, so waning shows earlier; constant (no births or deaths) |
| S | 999,800 | N − 200 |
| I | 200 | keep it at 200: shrinking it with N gives the same scaled curve |
| R | 0 | nobody is immune yet |
| `cases_so_far` | 0 | counter, not part of N |

**Rates per day**

| | waning on | waning off | meaning |
|---|---|---|---|
| β | 0.24 | 0.24 | infection |
| γ | 0.2 | 0.2 | infectious for 5 days |
| ω | 1/180 | 0 | immune for 180 days on average, or for ever |

β/γ = 1.2, so each case infects 1.2 people at the start.

**Length:** 449 days, numbered 0 to 448 as in the ebola file. The last cut-off is 392 and the horizon is 56,
so the last forecast day is 448.

**Noise:** none. **Solver tolerance:** `rtol=1e-8` (simbaML's default is 1e-3).

## Equations

    infection = β S I / N      recovery = γ I      waning = ω R

    dS = waning − infection
    dI = infection − recovery
    dR = recovery − waning
    d(cases_so_far) = infection

New cases on a day = `cases_so_far` at the end of the day − at its start. The drop in S would be
wrong here, because waning puts people back into S.

## Steps

1. Make a branch: `git switch -c waning-experiment`
2. From the repo root:

   ```bash
   PYTHONPATH=../SimbaML-hydra_refactor uv run python experiments/early_outbreak_detect_waning_immunity/make_synthetic.py
   ```

3. Check the curves:

   | | waning on | waning off |
   |---|---|---|
   | day 0 | 49.0 | 49.0 |
   | day 280 | 468 | 69 |
   | peak | 3,446 on day 144 | 3,006 on day 138 |
   | last day (448) | 586 | 0.2 |
   | all cases | 471,641 (47 % of N) | 314,269 (31 % of N) |

   With waning, "all cases" can count a person twice.

4. Add two data configs. `configs/data/waning_exp_sirs.yaml`:

   ```yaml
   # Synthetic SIRS new cases with known truth, no noise, made with simbaML:
   # experiments/early_outbreak_detect_waning_immunity/make_synthetic.py
   # Truth: beta 0.24, gamma 0.2, omega 1/180 (per day), I0 = 200.
   name: waning_exp_sirs
   path: data/simbaml_synthetic/waning_exp_sirs.csv
   col: "new_infections"
   location: null

   window:
     start: 0
     end: 100000

   time:
     time_col: null
     time_scaling: "max"

   population: 1000000

   modelling_space:
     observation_space: counts
     N: ${data.population}
     y_scaler: max
   ```

   `configs/data/waning_exp_sir.yaml` is the same, with `waning_exp_sir` in `name` and `path`, and omega 0 in
   the comment.

## Later, if wanted

A noisy version: add the noise to the daily cases, after the differences are taken. simbaML's own `noiser`
would also hit `cases_so_far`, and differencing a noisy running total magnifies the noise.
