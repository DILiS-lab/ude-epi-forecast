# N-conservation failure mode

Experiment for the paper section *"Failure mode related to conservation of $N$."*
This file is the entry point: it explains why the experiment exists, exactly how it's built, and how to reproduce it with the results and figures below with a single click.

## Hypothesis

For a UDE built on a compartmental prior, mass conservation (compartments add up to $N$) is essential for interpretable, accurate forecasts. Parameter- and process-correcting UDEs preserve $N$ by construction; a derivative-correcting UDE that scales $\dot S$ and $\dot I$ by independent NNs has no coupling forcing those corrections to cancel, so $N$ drifts — even when the observable fit looks fine. A soft conservation penalty added to the training loss holds $N$ flat *over the window it's computed on*, but that's not the same as fixing the underlying construction: drift resumes immediately once the model is asked to extrapolate past training (see fig1).

## Design

### The synthetic model and the UDEs used to recover it

**Ground truth:** a plain SIR with an extra quadratic infection term,

$$
\dot S = -\tfrac{\beta}{N}SI - \tfrac{\sigma}{N}SI^2, \qquad
\dot I = \tfrac{\beta}{N}SI + \tfrac{\sigma}{N}SI^2 - \gamma I, \qquad
\dot R = \gamma I.
$$

**Prior:** the *plain* SIR:

$$
\dot S = -\tfrac{\beta}{N}SI, \qquad \dot I = \tfrac{\beta}{N}SI - \gamma I, \qquad
\dot R = \gamma I,
$$

which each UDE augments with a **perturbative** NN correction at a different level (`q → q·exp(NN)` for a process or a derivative; for β, a logit link that keeps it inside its bounds; not an additive one), all trained to recover the missing term from data alone. The construction names below are the `architecture=` config names (see [`ude_consistency.py`](../../src/models/model_utils/ude_consistency.py)):

| construction      | correction                                                                                                      | resulting $\dot S$, $\dot I$                                          | conserves N?                                                                                                                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `process_perturbative`      | replaces the incidence process $\varphi=\tfrac{\beta}{N}SI$ with $\varphi' = \varphi\cdot e^{\mathrm{NN}(z)}$ | $\dot S=-\varphi'$, $\dot I=\varphi'-\gamma I$                       | yes — one correction, entering both equations with opposite sign, same as the true term                                                                                                       |
| `parameter_perturbative` | replaces $\beta$ with $\beta'$ inside the same incidence formula, where the odds $(\beta-L)/(U-\beta)$ are multiplied by $e^{\mathrm{NN}(z)}$, so $\beta'$ stays in its bounds $[L,U]$ | $\dot S=-\tfrac{\beta'}{N}SI$, $\dot I=\tfrac{\beta'}{N}SI-\gamma I$ | yes — same reasoning, correction still enters through a single shared flow                                                                                                                    |
| `derivative_perturbative`    | scales the two assembled derivatives by two *independent* NNs                                                  | $\dot S\cdot e^{\mathrm{NN}_1(z)}$, $\dot I\cdot e^{\mathrm{NN}_2(z)}$ | **no** — $\mathrm{NN}_1$ and $\mathrm{NN}_2$ are unrelated functions; nothing forces the two scaled derivatives to still sum to zero, so $\dot S'+\dot I'+\dot R\neq0$ in general |

### 1. Ground-truth data generator

The observable is daily new cases from an SIR with an extra quadratic infection term ($\sigma/N \cdot S I^2$), integrated forward and reduced to daily new infections, `new_infections = -ΔS` (S only ever loses mass to infection in this model, so the susceptibles lost between two consecutive days *is* that day's new-case count).

- [`src/priors/sir_quad.py`](../../src/priors/sir_quad.py) — `PriorSirQuad`: SIR + the extra term. Generator-only; the UDE models below never see this prior directly, only its output data.
- [`configs/priors/sir_quad.yaml`](../../configs/priors/sir_quad.yaml) — kinetics are fixed `KineticParameter`s (`trainable: false`; β=0.34, γ=0.18, σ=5e-5), tuned so daily new cases form a single wide bell peaking at ≈4% of N on day 51.
- [`configs/scripts/gen_prior.yaml`](../../configs/scripts/gen_prior.yaml) — driver config (N=1e4, `z0=[9999,1,0]`, 100 days).
- [`scripts/gen_synth_from_prior.py`](../../scripts/gen_synth_from_prior.py) — integrates `prior.derivs`, prints a generator sanity check (N conserved to ≈1e-6, attack rate, peak timing), and writes the CSV below (column `new_infections`).
- Output: [`data/synth_from_this_repo/sir_quad_nconservation.csv`](../../data/synth_from_this_repo/sir_quad_nconservation.csv) (checked in, so the experiment is reproducible without re-running the generator).

### 2. UDE construction types under test

All three train on a **plain SIR prior** (no knowledge of the quadratic term) and must learn the missing piece with a perturbative NN correction. A pure-prior baseline (`architecture=pure_prior`, no NN) runs alongside them:

| construction (`architecture=`)               | what the NN corrects             | conserves N?                                                 |
| ---------------------------------------------- | -------------------------------- | ------------------------------------------------------------ |
| `process_perturbative`                     | the incidence process            | yes, by construction                                         |
| `parameter_perturbative`                   | β(t)                            | yes, by construction                                         |
| `derivative_perturbative`                  | dS**and** dI independently | **no** — nothing forces the two corrections to cancel |

- [`configs/priors/sir_const.yaml`](../../configs/priors/sir_const.yaml) — the plain SIR prior the UDEs train on: β/γ are trainable `KineticParameter`s
  ([`src/priors/kinetic_params.py`](../../src/priors/kinetic_params.py)), which reparameterise an unconstrained scalar through a `sigmoid` **every time it's called**, so each stays inside its `[lower, upper]` for the whole training run and forecast. β starts at the true 0.34 and trains in **[0.05, 2.0]**; γ starts at the true 0.18 and trains in [0.17, 0.19]. I0 is seeded from the data.
  - β's range is wide on purpose: `parameter_perturbative` keeps the **corrected** β′ inside β's own bounds too, and matching the data needs β′ up to ≈0.43. An earlier tight range of [0.32, 0.36] capped β′ at 0.36 and collapsed the parameter-correcting arm onto the pure prior (forecast MAE 16.3).
  - γ is not corrected in any arm (`alpha_parameter: [1, 0]`), so its tight range only constrains the prior. It's a *little* unrealistic as forecasting (a real deployment wouldn't know γ this precisely).
  - The same file is shared, unchanged, by every arm, so it cannot explain why only `derivative_perturbative` breaks conservation; that's a structural property of how each construction assembles its correction.
- [`configs/data/sir_quad_nconservation.yaml`](../../configs/data/sir_quad_nconservation.yaml) — points at the generated CSV.

### 3. Experiment presets

- [`configs/presets/nconservation.yaml`](../../configs/presets/nconservation.yaml) — the 3-way (really 4-way, including a `pure_prior` no-NN baseline) comparison. Sweeps `architecture` as a config **group** (`pure_prior,process_perturbative,derivative_perturbative,parameter_perturbative`) so each construction stays paired with its correctly-sized `alpha` array; trains on the growth phase only (`train_fraction=0.5`, cutoff just before the day-51 peak) so N-drift shows up in the forecast window. Output is a fixed (non-timestamped) `hydra.sweep.dir: multirun/nconservation` so figures can be built from an exact, known path. Pinned overrides applied uniformly to every UDE (harmless no-ops for `pure_prior`, which has no NN):

  - Every arm is perturbative by choice of architecture: the construction name fixes the interaction type, so there is no separate `interaction_type` override.
  - `autonomous=true` — the NN sees only `[S, I, R]`, not `[t, S, I, R]`. `mlp.in_size` follows automatically (`nn_in_size` resolver).
  - Training pinned rather than inherited from the shared `training: standard`: `num_epochs=5000`, learning rate `5e-3` (exponential decay 0.9995), observations as counts scaled by their maximum.
  - Seeds swept as well as arms: `experiments.seed: range(0,100)`, one run per (arm, seed). The seed sets the starting values of the NN weights and of the initial condition; the data are noise-free, so the spread across seeds measures sensitivity to initialisation, not data noise. The pure prior has no NN and a data-seeded initial condition, so its runs are identical across seeds.
  - Per-run plots off (`master_panel` / `save_individual: false`): with one run per (arm, seed), `collect_and_plot.py` draws the figures from the saved results instead.
  - `training.patience: 1000000` — early stopping effectively disabled, so every UDE trains the full `num_epochs=5000`.
  - `/launchers: local_parallel` — the 4-way sweep runs concurrently (joblib, `n_jobs=4`) rather than one job at a time; MLflow logging is disabled by this launcher (SQLite can't handle concurrent writes from parallel jobs).
- [`configs/presets/nconservation_repair.yaml`](../../configs/presets/nconservation_repair.yaml) — trains the **derivative-correcting UDE with the conservation penalty** (the "repair" run): retrains `derivative_perturbative` with a soft mass-conservation penalty added to the loss (`compartment_simplex = mean((sum(z)/N - 1)^2)`, weighted equally with `mse`, overridden inline on top of `training: standard` — see the file). Mirrors all of `nconservation.yaml`'s overrides above (`autonomous` S/I/R-only input, `patience=1000000`, the same training/scaling pins, and the same seed sweep). Fixed sweep dir `multirun/nconservation_repair`.

#### How to run

Everything — data generation, the three UDEs and the pure-prior baseline, the repair run, and every figure below — reproduces with a single command from the repo root. It runs every arm over `N_SEEDS` seeds (default 100; 500 runs, roughly an hour on a laptop CPU with 4 in parallel):

```bash
bash experiments/n_conservation/run.sh
```

For a quick check with fewer seeds:

```bash
N_SEEDS=10 bash experiments/n_conservation/run.sh
```

See [`run.sh`](run.sh) for the four steps it runs in order, after first clearing both fixed output dirs so leftovers from earlier runs can't be plotted (regenerate data → `presets=nconservation` sweep → `presets=nconservation_repair` sweep → [`collect_and_plot.py`](collect_and_plot.py), which reads every run in the fixed `multirun/nconservation/` and `multirun/nconservation_repair/` directories, draws each arm as its median across seeds with a 5–95% band, and writes the figures plus a `summary.md`/`summary.csv` metrics table into [`figures/`](figures)). A run that crashes or produces non-finite output is left out of the medians and counted as failed in the summary.

## Results

Train on the growth phase (t ≤ 49), forecast through the peak and decline (t = 50–99). Conservation violation is `max|N(t)/N(0) - 1|` computed separately over each window; fit is mean absolute error (MAE) in daily new cases, likewise computed separately for the training window and the forecast. One seed (`seed=0`), 5000 epochs per arm; produced 2026-10-22.

| construction                    | fit MAE, new cases/day (train / forecast) | N violation (train / forecast)    | learned base β |
| -------------------------------- | ------------------------------------------ | --------------------------------- | -------------- |
| pure SIR prior (no NN)          | 5.7 / 9.9                                 | 4.8e-7 / 4.2e-7  (conserved)      | 0.380          |
| process-correcting              | 0.49 / 3.7                                | 2.4e-7 / 2.4e-7  (conserved)      | 0.343          |
| parameter-correcting            | 0.51 / 3.8                                | 1.8e-7 / 3.6e-7  (conserved)      | 0.344 (β′ 0.33–0.43) |
| derivative-correcting           | 0.98 / **7.0**                            | **14.7% / 14.5%**  (drifted)      | 0.336          |
| derivative-correcting + penalty | 0.90 / **23.4**                           | **0.3% / 12.4%**  (drifted)       | 0.383          |

The true values are β = 0.34 and γ = 0.18. "Learned base β" is the prior's own trainable β, before any correction; for the parameter-correcting arm, the effective β′(t) the model integrates with is given in brackets.

* The **pure SIR prior** conserves N but structurally cannot represent the extra σSI²/N term. It compensates by moving its own parameters away from the truth (β 0.34→0.380, γ 0.18→0.172): its peak is 5.6% low and its tail too high, for a forecast MAE of 9.9.
* **Rows 2 & 3:** The **process-correcting** and **parameter-correcting** UDEs supply the missing term through the NN, keep the prior's β at the true value (0.343–0.344), and conserve N to ≈1e-7 in both windows. Their forecast MAE (3.7–3.8) is the best of all arms, about 2.6× better than the pure prior.
* **Row 4:** The **derivative-correcting** UDE fits the training window nearly as well (MAE 0.98) and keeps β near the truth (0.336), but N is not conserved: it rises **+14.7%** by the train cutoff, then falls back through zero and ends 4.7% *below* N(0). Its forecast (MAE 7.0) is about twice the conserving UDEs'. It still beats the pure prior, so the cost of breaking conservation here is a physically wrong state and a worse forecast, not a total failure: the forecast declines too fast (fig2), and the compartments end off the truth (fig4).
* **Row 5:** The `compartment_simplex` penalty holds N almost exactly **only where it's computed**: drift during training falls from 14.7% to 0.3%, but in the forecast N still drifts 12.4%, almost as much as without the penalty. It also makes forecasting much worse (MAE 7.0 → 23.4, worse than even the pure prior): the forecast collapses after the peak. Part of the correction moved into the prior instead (base β 0.383, far from the true 0.34). So the penalty is not a fix for the construction: it hides the violation on the training window and moves it into the forecast.

### fig1 — population conservation

![fig1_conservation](figures/fig1_conservation.png)

Relative population drift $100\,(N(t)/N(0)-1)$ per UDE. Each UDE trains its own free initial condition, so the plot compares **relative** drift (0 = conserved), not absolute N. The pure-prior, parameter- and process-correcting lines sit flat on zero throughout (they overlap). `derivative_perturbative` (red) starts drifting from about day 20, peaks at +14.7% right at the train cutoff, then falls through zero around day 64 and settles at −4.7%: the drift is not monotonic, so a check at a single time can miss it. The penalty run (purple) stays within ±0.4% through training and a couple of days past the cutoff, then falls steadily from about day 52 to −12.4% by day 100: the penalty only constrains N where it is evaluated.

### fig2 — fit to daily new cases

![fig2_fit](figures/fig2_fit.png)

Observed daily new cases vs. each UDE's prediction. `pure_prior` (blue) underfits the peak (387 vs. 410, 5.6% low) and then sits above the decline (+7.6 cases/day on average over days 55–90). `process_perturbative`/`parameter_perturbative` (green/orange; orange is hidden under green) track the data throughout. `derivative_perturbative` (red) hits the peak (+0.4%), then declines too fast, sitting below the data for most of the tail (−8.8 cases/day on average over days 55–90). The penalty run (purple) peaks 2% low and collapses much too fast after the peak (−26.6 cases/day over days 55–90), which is where its MAE of 23.4 comes from.

### fig3 — learned NN correction

![fig3_correction](figures/fig3_correction.png)

Each UDE's learned correction over time (corrected minus uncorrected value, in physical units), against the exact correction it would need to recover the missing σSI²/N term along the true trajectory (dotted). The NN sees only `[S, I, R]` here (`autonomous=true`), not `[t, S, I, R]`, so the correction is a function of the compartments, not directly of time.

- **parameter-correcting:** the shift to β follows its target up to the cutoff and peaks at ≈0.083 just after it (target ≈0.096), but then plateaus at ≈0.073 instead of decaying to 0. This barely affects the forecast, because incidence β′SI/N is small by then; it does mean β′ is not interpretable in the tail.
- **process-correcting:** follows its target closely throughout, peaking slightly early and slightly low (≈80 vs. ≈85 people/day).
- **derivative-correcting:** does not resemble its target at all. The dS correction is *positive* before the cutoff (up to ≈+97 people/day, slowing the loss of susceptibles; the target is negative) and strongly negative after it, while the dI correction stays small. The fit comes out right, but through mismatched dS and dI corrections; their sum is exactly the change in N seen in fig1.
- **derivative-correcting + penalty:** around the peak, at the very end of training, the dS and dI corrections are roughly equal and opposite (≈−66 and ≈+86 people/day), like the true term; that's what the penalty rewards. After the cutoff they stop cancelling: dI turns strongly negative (≈−85 people/day at day 56) while dS is only moderately negative, removing people from both compartments, so N falls and I declines too fast.

### fig4 — compartment dynamics

![fig4_compartments](figures/fig4_compartments.png)

Each panel shows one UDE's S/I/R trajectories (solid) and total N (solid black), with the true generator trajectory overlaid in the same colors (dotted) — computed directly from `PriorSirQuad` with the exact generator parameters, not read from the UDE's own fit.

- **Conserving UDEs** (`pure_prior`, `parameter_perturbative`, `process_perturbative`): N stays flat at ≈10,000 throughout, and S/I/R track the truth closely. The pure prior's compartments look right despite its 5.6% low peak in daily new cases, because its shifted β/γ compensate.
- **`derivative_perturbative`**: N rises to ≈11,470 at the cutoff, then falls to ≈9,530 by day 100. S falls too late before the cutoff and ends too low (≈1,360 vs. ≈1,500), and R ends ≈320 people below the truth (≈8,170 vs. ≈8,490).
- **Penalty run**: N stays at ≈10,000 through training, then falls to ≈8,760. I declines too fast after the peak, so S ends ≈2,100 (true ≈1,500) and R ≈6,650 (true ≈8,500): the most physically wrong final state of any arm.
