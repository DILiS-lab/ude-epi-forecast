# N-conservation failure mode

Experiment for the paper section *"Failure mode related to conservation of $N$."*
This file is the entry point: it explains why the experiment exists, exactly how it's built, and how to reproduce it with the results and figures below with a single click.

## Hypothesis

For a UDE built on a compartmental prior, mass conservation (compartments add up to $N$) is essential for interpretable, accurate forecasts. Parameter- and process-correcting UDEs preserve $N$ by construction; a derivative-correcting UDE that adds independent NNs to $\dot S$ and $\dot I$ has no coupling forcing those corrections to cancel, so $N$ drifts — even when the observable fit looks fine. A soft conservation penalty added to the training loss holds $N$ flat *over the window it's computed on*, but that's not the same as fixing the underlying construction: drift resumes immediately once the model is asked to extrapolate past training (see fig1).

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

which each UDE augments with a **perturbative** NN correction (`q → q·(1+NN)`, not an additive one) at a different level, all trained to recover the missing term from data alone:

| UDE               | correction                                                                                                      | resulting $\dot S$, $\dot I$                                          | conserves N?                                                                                                                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ude_flow`      | replaces the incidence process $\varphi=\tfrac{\beta}{N}SI$ with $\varphi' = \varphi\cdot(1+\mathrm{NN}(z))$ | $\dot S=-\varphi'$, $\dot I=\varphi'-\gamma I$                       | yes — one correction, entering both equations with opposite sign, same as the true term                                                                                                       |
| `ude_parameter` | replaces $\beta$ with $\beta' = \beta\cdot(1+\mathrm{NN}(z))$ inside the same incidence formula              | $\dot S=-\tfrac{\beta'}{N}SI$, $\dot I=\tfrac{\beta'}{N}SI-\gamma I$ | yes — same reasoning, correction still enters through a single shared flow                                                                                                                    |
| `ude_derivs`    | scales the two assembled derivatives by two *independent* NNs                                                  | $\dot S\cdot(1+\mathrm{NN}_1(z))$, $\dot I\cdot(1+\mathrm{NN}_2(z))$ | **no** — $\mathrm{NN}_1$ and $\mathrm{NN}_2$ are unrelated functions; nothing forces the two scaled derivatives to still sum to zero, so $\dot S'+\dot I'+\dot R\neq0$ in general |

Note that for *this* prior the first two rows are not merely both conserving — they are **algebraically the same model**. β enters the incidence $\tfrac{\beta}{N}SI$ linearly, so scaling β by $(1+\mathrm{NN})$ and then forming the product is identical to forming the product and then scaling it. Both must therefore learn the same dimensionless correction $\tfrac{\sigma}{\beta}I$, and fig5 confirms they do. (This equivalence is a property of the linear-in-β mass-action term, not a general one: with a prior whose parameter enters nonlinearly, or with more than one flow sharing a parameter, the parameter and process levels would genuinely differ.)

### 1. Ground-truth data generator

The observable is daily new cases from an SIR with an extra quadratic infection term ($\sigma/N \cdot S I^2$), integrated forward and reduced to `new_cases = -ΔS` (S only ever loses mass to infection in this model, so the susceptibles lost between two consecutive days *is* that day's new-case count).

- [`src/priors/sir_quad.py`](../../src/priors/sir_quad.py) — `PriorSirQuad`: SIR + the extra term. Generator-only; the UDE models below never see this prior directly, only its output data.
- [`configs/priors/sir_quad.yaml`](../../configs/priors/sir_quad.yaml) — kinetics are `FixedConstant` (β=0.34, γ=0.18, σ=5e-5), tuned so daily new cases form a single wide bell peaking at ≈4% of N on day 51.
- [`configs/scripts/gen_prior.yaml`](../../configs/scripts/gen_prior.yaml) — driver config (N=1e4, `z0=[9999,1,0]`, 100 days).
- [`scripts/gen_synth_from_prior.py`](../../scripts/gen_synth_from_prior.py) — integrates `prior.derivs`, prints a generator sanity check (N conserved to ≈1e-6, attack rate, peak timing), and writes the CSV below.
- Output: [`data/synth_from_this_repo/sir_quad_nconservation.csv`](../../data/synth_from_this_repo/sir_quad_nconservation.csv) (checked in, so the experiment is reproducible without re-running the generator).

### 2. UDE construction types under test

All three train on a **plain SIR prior** (no knowledge of the quadratic term) and must learn the missing piece with a perturbative NN correction:

| construction (`interaction_level`)           | what the NN corrects             | conserves N?                                                 |
| ---------------------------------------------- | -------------------------------- | ------------------------------------------------------------ |
| `process` (`architecture=ude_flow`)        | the incidence process            | yes, by construction                                         |
| `parameter` (`architecture=ude_parameter`) | β(t)                            | yes, by construction                                         |
| `derivs` (`architecture=ude_derivs`)       | dS**and** dI independently | **no** — nothing forces the two corrections to cancel |

- [`configs/priors/sir_const.yaml`](../../configs/priors/sir_const.yaml) — the plain SIR prior the UDEs train on: β/γ use `BoundedConstant`
  ([`src/priors/kinetic_params.py`](../../src/priors/kinetic_params.py)), which reparameterises an unconstrained scalar through a `sigmoid` **every time it's called** — this is a hard box constraint enforced for the entire training run and forecast, not just an initialisation: β is structurally incapable of ever leaving [0.32,0.36] (similarly γ∈[0.17,0.19]). I0 is seeded from the data. It's a *little* unrealistic as forecasting (a real deployment wouldn't know β/γ this precisely), but it can't be responsible for the N-conservation finding itself: the same bound is shared, unchanged, across all three UDEs (`ude_flow`/`ude_derivs`/`ude_parameter` all use this one file), so it cannot explain why only `ude_derivs` breaks conservation — that's a structural property of how each construction assembles its correction, not of how tightly β/γ are constrained.
- [`configs/data/sir_quad_nconservation.yaml`](../../configs/data/sir_quad_nconservation.yaml) — points at the generated CSV.

### 3. Experiment presets

- [`configs/presets/nconservation.yaml`](../../configs/presets/nconservation.yaml) — the 3-way (really 4-way, including a `pure_prior` no-NN baseline) comparison. Sweeps `architecture` as a config **group** (`pure_prior,ude_flow,ude_derivs,ude_parameter`) so each UDE's `interaction_level` stays paired with its correctly-sized `alpha` array; trains on the growth phase only (`train_fraction=0.5`, cutoff just before the day-51 peak) so N-drift shows up in the forecast window. Output is a fixed (non-timestamped) `hydra.sweep.dir: multirun/nconservation` so figures can be built from an exact, known path. Pinned overrides applied uniformly to every UDE (harmless no-ops for `pure_prior`, which has no NN):

  - `interaction_type=perturbative` (`q·(1+α·NN)`)
  - `autonomous=true` with `mlp.in_size: ${priors.latent_dim}` — the NN sees only `[S, I, R]`, not `[t, S, I, R]`. `in_size` drops the `+1` accordingly.
  - `training.patience: 1000000` — early stopping effectively disabled, so every UDE trains the full `num_epochs=5000`.
  - `/launchers: local_parallel` — the 4-way sweep runs concurrently (joblib, `n_jobs=4`) rather than one job at a time; MLflow logging is disabled by this launcher (SQLite can't handle concurrent writes from parallel jobs).
- [`configs/presets/nconservation_repair.yaml`](../../configs/presets/nconservation_repair.yaml) — trains the **derivative-correcting UDE with the conservation penalty** (the "repair" run): retrains `ude_derivs` with a soft mass-conservation penalty added to the loss (`compartment_simplex = mean((sum(z)/N - 1)^2)`, weighted equally with `mse`, overridden inline on top of `training: standard` — see the file). Mirrors all of `nconservation.yaml`'s overrides above (`perturbative`, `autonomous` S/I/R-only input, `patience=1000000`). Fixed `hydra.run.dir: outputs/nconservation_repair`.

#### How to run

Everything — data generation, all four UDEs, the repair run, and every figure below — reproduces with a single command from the repo root:

```bash
bash experiments/n_conservation/run.sh
```

See [`run.sh`](run.sh) for the four steps it runs in order (regenerate data → `presets=nconservation` sweep → `presets=nconservation_repair` → [`collect_and_plot.py`](collect_and_plot.py), which reads the fixed `multirun/nconservation/` and `outputs/nconservation_repair/` directories and writes the figures into [`experiments/n_conservation/figures`](experiments/n_conservation/figures)).

## Results

Train on the growth phase (days 1-50), forecast through the peak and decline (51-100). Conservation violation is `max|N(t)/N(0) - 1|` computed separately over each window; fit is mean absolute error (MAE) in daily new cases, likewise computed separately for the training window and the forecast.

| construction                    | fit MAE, new cases/day (train / forecast) | N violation (train / forecast)    |
| -------------------------------- | ------------------------------------------ | --------------------------------- |
| pure SIR prior (no NN)          | 6.8 / 16.4                                | 2.4e-7 / 2.4e-7  (conserved)      |
| process-correcting              | 0.45 / 4.7                                | 2.4e-7 / 3.6e-7  (conserved)      |
| parameter-correcting            | 0.44 / 4.6                                | 3.0e-7 / 3.0e-7  (conserved)      |
| derivative-correcting           | 0.44 /**18.7**                      | **9.6% / 12.3%**  (drifted) |
| derivative-correcting + penalty | 0.76 /**17.9**                     | **2.4% / 4.8%**  (drifted)  |

* The **pure SIR prior** baseline conserves N but structurally cannot represent the extra σSI²/N term: forecast MAE 16.4 new cases/day — motivating the need for correction.
* **Rows 2 & 3:** The **process-correcting** and **parameter-correcting** UDEs supply that correction: forecast MAE drops to 4.6-4.7 (vs. 16.4 for the no-NN baseline), and they conserve N to ≈1e-7 in both windows.
* **Row 4:** The **derivative-correcting** UDE fits the training window as well as the other two corrected UDEs (MAE 0.44), but its **forecast MAE (18.7) is worse than the pure SIR prior baseline's (16.4)** — despite having no NN correction at all, the baseline forecasts more accurately overall than the derivative-correcting UDE does. This is a more complete picture than a single peak-timing/-magnitude number would give: fig2 shows the derivative-correcting UDE's forecast visibly sitting above the true decline for most of the tail, not just missing at one point. And it still isn't mass-conserving: N drifts +9.6% by the end of training and +12.3% by day 100 — smaller in absolute terms than the original additive/full-state/early-stopped configuration's +336%, but the same qualitative failure, since nothing about the construction itself changed: two independent NNs on dS and dI, with nothing forcing them to cancel.
* **Row 5:** Adding the `compartment_simplex` penalty to the derivative-correcting UDE (the repair run) roughly halves the drift in both windows (train: 9.6%→2.4%, forecast: 12.3%→4.8%), at the cost of a worse training fit (MAE 0.44→0.76). Its forecast MAE (17.9) barely improves on the unpenalised derivative-correcting UDE's (18.7) and is still far worse than process-/parameter-correcting (4.6-4.7). So the penalty is a real, effective mitigation for the conservation violation specifically, but it is **not** a fix for forecast accuracy — on that axis the derivative-level construction stays the worst UDE tested, penalty or not.

### fig1 — population conservation

![fig1_conservation](figures/fig1_conservation.png)

Relative population drift $100\,(N(t)/N(0)-1)$ per UDE. Each UDE still trains its own free initial condition, so `N(0)` can differ slightly from one UDE to another; the plot therefore still compares **relative** drift (0 = conserved), not absolute N. The process-correcting/parameter-correcting/pure-prior lines sit flat on zero throughout, both in training and forecast. `ude_derivs` (red) starts drifting around day ≈35, reaches +9.6% right at the train cutoff, and keeps climbing to +12.3% by day 100 before flattening out — a smooth, monotonic drift, not the sharp dip-then-runaway shape seen under the old additive/full-state configuration. `ude_derivs` + penalty (purple) stays close to flat through training (small negative dip, ≤2.4%), then overshoots to a +4.8% bump just after the cutoff — its single worst point — before swinging back down through zero into slightly negative territory, settling around −4.5% by day 100. So the penalty doesn't just shrink the drift uniformly; it changes its character; smaller in magnitude, but non-monotonic, crossing the true value rather than only drifting away from it.

### fig2 — fit to daily new cases

![fig2_fit](figures/fig2_fit.png)

Observed daily new cases vs. each UDE's prediction. `pure_prior` (blue) clearly underfits the peak (≈16% low). `ude_flow`/`ude_parameter` (orange/green) track the data almost exactly throughout, matching their low forecast MAE (4.6-4.7) in the table. `ude_derivs` (red) sits visibly *above* the true decline for most of the tail (days 55-90) — not a dramatic non-physical overshoot, but a small, sustained bias in the same direction for 35+ days, which is exactly what racks up a forecast MAE (18.7) worse than the no-NN baseline despite the peak itself landing close to right. `ude_derivs` + penalty (purple) dips slightly *below* the data and the other UDEs just before and at the peak, then tracks the decline closely — visually better-behaved than the unpenalised red line, but its MAE (17.9) shows the improvement is smaller than it looks here.

### fig3 — learned NN correction (physical units)

![fig3_correction](figures/fig3_correction.png)

Each UDE's learned correction over time, in **physical units** — that is, the actual amount added to the quantity the NN corrects, $q\cdot\mathrm{NN}(z)$, not the NN output itself. The NN sees only `[S, I, R]` here (`autonomous=true`), not `[t, S, I, R]` — the plotted correction is a function of the compartments, not directly of the training-window position. Dotted lines are the exact target each NN should have learned (`ground_truth_correction_targets`). Shows what each construction type actually learned to represent the missing quadratic term, and — for the derivative-correcting UDE — the independent dS/dI corrections that aren't required to cancel.

> **Careful — the y-scales are not comparable across panels.** Each panel plots the correction to a *different* base quantity, in different units: the process panel corrects the incidence flow $\varphi=\tfrac{\beta}{N}SI$ (people/day, magnitude $10^2$–$10^3$), while the parameter panel corrects the rate $\beta$ (per-day, magnitude $\approx0.34$). Their heights therefore differ by the factor $\varphi/\beta = SI/N$, which is $\mathcal{O}(10^2)$ here. That is a units artefact, **not** evidence the two UDEs learned different corrections — as fig5 shows, they learned the same one.

### fig5 — raw NN output: process and parameter learn the *same* correction

![fig5_raw_correction](figures/fig5_raw_correction.png)

Same panel layout as fig3, but plotting the **raw, dimensionless multiplier** $m_\theta(z)$ the network actually outputs — *before* it is multiplied into its per-arm base quantity. This is the apples-to-apples view fig3 can't give, and it makes an analytic claim visible: under the perturbative rule $q\to q\,(1+m_\theta)$, the process- and parameter-correcting UDEs are **mathematically the same model**, and must learn the identical function.

Both constructions have to reproduce the one missing term, $\mathrm{quad}=\tfrac{\sigma}{N}SI^2$. Dividing that target by whichever base quantity each one injects it into:

$$
\underbrace{\frac{\mathrm{quad}}{\varphi} = \frac{(\sigma/N)\,SI^2}{(\beta/N)\,SI}}_{\text{process: base } \varphi=\frac{\beta}{N}SI}
= \frac{\sigma}{\beta}I
= \underbrace{\frac{\sigma I}{\beta}}_{\text{parameter: base } \beta}
$$

Both reduce to the **same dimensionless fraction $\tfrac{\sigma}{\beta}I$** — the base quantity cancels. Concretely: scaling $\beta$ by $(1+m)$ and then forming $\tfrac{\beta}{N}SI$ is identical to forming $\tfrac{\beta}{N}SI$ and then scaling it by $(1+m)$, because $\beta$ enters the incidence linearly and $m$ multiplies it. The correction commutes with the mass-action product, so *where* along that product you inject it is immaterial — only fig3's choice of y-axis made the two look different.

So in fig5 the process and parameter panels should show their NN curves lying on top of each other and on the shared dotted target $\tfrac{\sigma}{\beta}I$ (computed in `ground_truth_raw_targets`, with the generator's β=0.34, σ=5e-5, along the true $I(t)$) — a linear-in-$I$ ramp that peaks with the epidemic. This is the cleanest confirmation that both mass-conserving constructions recovered the true missing physics, and that their identical fit metrics in the results table (MAE 0.45 vs 0.44 train, 4.7 vs 4.6 forecast — differing only at the level of optimiser noise) are not a coincidence but a structural identity.

The derivative-correcting panel is the contrast, and it carries no dotted target on purpose: its base is the *assembled* $\dot S$/$\dot I$, which passes through zero near the peak ($\dot I=0$ at the peak, by definition), so the multiplier required to hit the true correction is **singular** there. A perturbative correction to a quantity that vanishes cannot express a nonzero correction at that point — which is a second, independent way of seeing why the derivative level is the pathological place to put the NN, quite apart from the mass-conservation failure that is this experiment's headline.

### fig4 — compartment dynamics

![fig4_compartments](figures/fig4_compartments.png)

Each panel shows one UDE's S/I/R trajectories (solid) and total N (solid black), with the true generator trajectory overlaid in the same colors (dotted, alpha 0.5) — computed directly from `PriorSirQuad` with the exact generator parameters, not read from the UDE's own fit.

- **Conserving UDEs** (`pure_prior`, `ude_parameter`, `ude_flow`): N stays flat at the true population (≈10,000) throughout. Their S/I/R curves track the dotted ground truth closely — the only visible gap is `pure_prior`'s peak, which lands slightly early/high (its solid I curve runs a little ahead of the dotted one).
- **`ude_derivs`**: N drifts up to **≈11,230** by day 100, matching the +12.3% forecast violation in the results table, clearly off the flat line the conserving UDEs hold.
- **Repair run**: N ends at **≈9,550** — closer to the true 10,000 than `ude_derivs`, but drifted to the *other side* of it. This matches fig1, where the repair run's drift swings negative by day 100.
