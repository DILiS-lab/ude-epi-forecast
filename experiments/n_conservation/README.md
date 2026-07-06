# N-conservation failure mode

Experiment for the paper section *"Failure mode related to conservation of $N$."*
This file is the entry point: it explains why the experiment exists, exactly how it's built, and how to reproduce it with the results and figures below with a single click.

## Hypothesis

For a UDE built on a compartmental prior, mass conservation (compartments add up to $N$) is essential for interpretable, accurate forecasts. Parameter- and process-correcting UDEs preserve $N$ by construction; a derivative-correcting UDE that adds independent NNs to $\dot S$ and $\dot I$ has no coupling forcing those corrections to cancel, so $N$ drifts — even when the observable fit looks fine. A soft conservation penalty added to the training loss holds $N$ flat *over the window it's computed on*, but that's not the same as fixing the underlying construction: drift resumes almost immediately once the model is asked to extrapolate past training (see fig1).

Ground truth: an SIR whose $S\to I$ process carries an extra term,
$\dot S = -\tfrac{\beta}{N}SI - \tfrac{\sigma}{N}SI^2$, etc. The extra term enters only
the infection process, so all three construction types can represent it exactly — this
isolates the effect of the *construction type* from approximation capacity.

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

which each UDE augments with an additively-injected NN correction at a different level, all trained to recover the missing term from data alone:

| UDE               | correction                                                                                               | resulting$\dot S$, $\dot I$                                                                              | conserves N?                                                                                                                                                                  |
| ----------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ude_flow`      | replaces the incidence flow$\varphi=\tfrac{\beta}{N}SI$ with $\varphi' = \varphi + \mathrm{NN}(t,z)$ | $\dot S=-\varphi'$, $\dot I=\varphi'-\gamma I$                                                           | yes — one correction, entering both equations with opposite sign, same as the true term                                                                                      |
| `ude_parameter` | replaces$\beta$ with $\beta' = \beta + \mathrm{NN}(t,z)$ inside the same incidence formula           | $\dot S=-\tfrac{\beta'}{N}SI$, $\dot I=\tfrac{\beta'}{N}SI-\gamma I$                                     | yes — same reasoning, correction still enters through a single shared flow                                                                                                   |
| `ude_derivs`    | adds two *independent* NNs directly to the assembled derivatives                                      | $\dot S=-\tfrac{\beta}{N}SI+\mathrm{NN}_1(t,z)$, $\dot I=\tfrac{\beta}{N}SI-\gamma I+\mathrm{NN}_2(t,z)$ | **no** — $\mathrm{NN}_1$ and $\mathrm{NN}_2$ are unrelated functions; nothing forces $\mathrm{NN}_1=-\mathrm{NN}_2$, so $\dot S+\dot I+\dot R\neq0$ in general |

### 1. Ground-truth data generator

The observable is daily new cases from an SIR with an extra quadratic infection term ($\sigma/N \cdot S I^2$), integrated forward and reduced to `new_cases = -ΔS` (S only ever loses mass to infection in this model, so the susceptibles lost between two consecutive days *is* that day's new-case count).

- [`src/priors/sir_quad.py`](../../src/priors/sir_quad.py) — `PriorSirQuad`: SIR + the extra term. Generator-only; the UDE models below never see this prior directly, only its output data.
- [`configs/priors/sir_quad.yaml`](../../configs/priors/sir_quad.yaml) — kinetics are `FixedConstant` (β=0.34, γ=0.18, σ=5e-5), tuned so daily new cases form a single wide bell peaking at ~4% of N on day 51.
- [`configs/scripts/gen_prior.yaml`](../../configs/scripts/gen_prior.yaml) — driver config (N=1e4, `z0=[9999,1,0]`, 100 days).
- [`scripts/gen_synth_from_prior.py`](../../scripts/gen_synth_from_prior.py) — integrates `prior.derivs`, prints a generator sanity check (N conserved to ~1e-6, attack rate, peak timing), and writes the CSV below.
- Output: [`data/synth_from_this_repo/sir_quad_nconservation.csv`](../../data/synth_from_this_repo/sir_quad_nconservation.csv) (checked in, so the experiment is reproducible without re-running the generator).

### 2. UDE construction types under test

All three train on a **plain SIR prior** (no knowledge of the quadratic term) and must learn the missing piece with an additive NN correction:

| construction (`interaction_level`)           | what the NN corrects             | conserves N?                                                 |
| ---------------------------------------------- | -------------------------------- | ------------------------------------------------------------ |
| `flow` (`architecture=ude_flow`)           | the incidence flow               | yes, by construction                                         |
| `parameter` (`architecture=ude_parameter`) | β(t)                            | yes, by construction                                         |
| `derivs` (`architecture=ude_derivs`)       | dS**and** dI independently | **no** — nothing forces the two corrections to cancel |

- [`configs/priors/sir_const.yaml`](../../configs/priors/sir_const.yaml) — the plain SIR prior the UDEs train on: β/γ use `BoundedConstant`
  ([`src/priors/kinetic_params.py`](../../src/priors/kinetic_params.py)), which reparameterises an unconstrained scalar through a `sigmoid` **every time it's called** — this is a hard box constraint enforced for the entire training run and forecast, not just an initialisation: β is structurally incapable of ever leaving [0.32,0.36] (similarly γ∈[0.17,0.19]). I0 is seeded from the data. This is a training-stability fix, not part of the hypothesis (it exists to stop the optimizer collapsing to a zero-epidemic minimum — see the note on the parameter-correcting UDE below). It's a *little* unrealistic as forecasting (a real deployment wouldn't know β/γ this precisely), but it can't be responsible for the N-conservation finding itself: the same bound is shared, unchanged, across all three UDEs (`ude_flow`/`ude_derivs`/`ude_parameter` all use this one file), so it cannot explain why only `ude_derivs` breaks conservation — that's a structural property of how each construction assembles its correction, not of how tightly β/γ are constrained.
- [`configs/data/sir_quad_nconservation.yaml`](../../configs/data/sir_quad_nconservation.yaml) — points at the generated CSV.
- [`src/models/ude.py`](../../src/models/ude.py) — added a `clamp_state` flag (default off) that clips the latent state to be non-negative before computing the vector field, so the derivative-correcting UDE's ODE stays integrable when its unconstrained NN correction would otherwise drive a compartment negative.

### 3. Experiment presets

- [`configs/presets/nconservation.yaml`](../../configs/presets/nconservation.yaml) — the
  3-way (really 4-way, including a `pure_prior` no-NN baseline) comparison. Sweeps `architecture` as a config **group** (`pure_prior,ude_flow,ude_derivs,ude_parameter`) so each UDE's `interaction_level` stays paired with its correctly-sized `alpha` array; pins `interaction_type=additive` and `clamp_state=true` for every UDE; trains on the growth phase only (`train_fraction=0.5`, cutoff just before the day-51 peak) so N-drift shows up in the forecast window. Output is a fixed (non-timestamped) `hydra.sweep.dir: multirun/nconservation` so figures can be built from an exact, known path.
- [`configs/presets/nconservation_repair.yaml`](../../configs/presets/nconservation_repair.yaml) — trains the **derivative-correcting UDE with the conservation penalty** (the "repair" run): retrains `ude_derivs` with a soft mass-conservation penalty added to the loss (`compartment_simplex = mean((sum(z)/N - 1)^2)`, weighted equally
  with `mse`, overridden inline on top of `training: standard` — see the file). Fixed `hydra.run.dir: outputs/nconservation_repair`.

#### How to run

Everything — data generation, all four UDEs, the repair run, and every figure below — reproduces with a single command from the repo root:

```bash
bash experiments/n_conservation/run.sh
```

See [`run.sh`](run.sh) for the four steps it runs in order (regenerate data → `presets=nconservation` sweep → `presets=nconservation_repair` → [`collect_and_plot.py`](collect_and_plot.py), which reads the fixed `multirun/nconservation/` and `outputs/nconservation_repair/` directories and writes the figures into [`experiments/n_conservation/figures`](experiments/n_conservation/figures)).

## Results

Train on the growth phase (days 1-50), forecast through the peak and decline (51-100). Conservation violation is `max|N(t)/N(0) - 1|` computed separately over each window; peak error is likewise reported for both the training window and the forecast.

| construction                     | fit (train / forecast peak err) | N violation (train / forecast)               |
| ------------------------------- | ------------------------------- | -------------------------------------------- |
| pure SIR prior (no NN)          | −16.0% / −17.5%               | 3.6e-7 / 4.8e-7  (conserved)                 |
| process-correcting               | −0.2% / −0.8%                 | 2.4e-7 / 3.6e-7  (conserved)                 |
| parameter-correcting            | −0.6% / −1.5%                 | 1.2e-7 / 3.6e-7  (conserved)                 |
| derivative-correcting           | 0.2% /**66.4%**           | **0.95 (drifted) / 3.36 (drifted)**    |
| derivative-correcting + penalty | −0.0% /**0.3%**          | **0.019 (conserved) / 1.46 (drifted)** |

* The **pure SIR prior** baseline conserves N but structurally cannot represent the extra
  σSI²/N term, so it underfits the peak by ~16% — motivating the correction.
* **Rows 2 & 3:** The **process-correcting** and **parameter-correcting** UDEs supply that correction: they fit to ≤0.6% (train) / ≤1.5%
  (forecast), conserve N to ~1e-7 in both windows, and follow the true decline.
* **Row 4:** The **derivative** UDE fits the training-window incidence well (0.2% peak error) but N is
  already drifting *during training itself* (+95% by the cutoff), and that drift keeps
  compounding through the forecast, reaching +336% by day 100, with the forecast
  exploding *upward* to ~680 new cases instead of declining (66% peak error) — a
  non-physical trajectory.
* **Row 5:** Adding the `compartment_simplex` penalty to the derivative-correcting UDE (the repair run) keeps N much closer to flat during training (+1.9% vs. +95% unpenalised), but the penalty is only ever computed on the training solve — it says nothing about the extrapolated trajectory, and drift resumes at close to the unpenalised rate right after the cutoff, reaching +145% by day 100 (vs. +336% unpenalised: smaller, but still far from
  conserved, not repaired).

### fig1 — population conservation

![fig1_conservation](figures/fig1_conservation.png)

Relative population drift $100\,(N(t)/N(0)-1)$ per UDE. `compartments_raw` (what `N(t)` is computed from) is now in true physical units — real population counts, via `target_scaler.inverse_transform` (see fig4 for the absolute numbers). Each UDE still trains its own free initial condition, so `N(0)` can differ slightly from one UDE to another; the plot therefore still compares **relative** drift (0 = conserved), not absolute N. The process-correcting/parameter-correcting/pure-prior lines sit flat on zero throughout, both in training and forecast. `ude_derivs` (red) is **not** flat even during training: it dips to about −95% by day ~8, crosses back near
zero around day ~40 (near-zero there is coincidental, not conserved), then keeps rising past the cutoff to +336% by day 100 — a single continuous drift that just happens to pass through zero mid-training, not a clean "trains fine, then breaks." `ude_derivs` + penalty (purple) is held much closer to flat through training (max +1.9% there) — that is where the penalty is actually enforced — but right at the cutoff it starts drifting
at close to the same rate as the unpenalised red line, ending at +145% instead of +336%. The penalty delays and dampens the drift, it does not stop it.

### fig2 — fit to daily new cases

![fig2_fit](figures/fig2_fit.png)

Observed daily new cases vs. each UDE's prediction. All UDEs track the training window; the split shows up in the forecast half, where `pure_prior` underfits the peak, `ude_derivs` overshoots into a non-physical late/high peak, and `ude_flow`/`ude_parameter`/the repaired `ude_derivs` all track the true decline.

### fig3 — learned NN correction

![fig3_correction](figures/fig3_correction.png)

Each UDE's learned correction over time, in physical units (people/day for the flow and derivative corrections; a per-day rate for the β correction — no conversion needed there since kinetic parameters are never rescaled in this experiment). Shows what each construction type actually learned to represent the missing quadratic term, and — for the derivative-correcting UDE — the independent dS/dI corrections that aren't required to cancel. Concretely: the process-correcting UDE (`ude_flow`)'s correction peaks at **~63 people/day**, against that UDE's own peak *base* incidence flow of **~347 people/day** — a real, substantial ~18% correction, not the negligible-looking `~0.15` you'd see if this were still plotted in the model's internal scaled units (it used to be, before `compartments_raw`/`correction_traj` were fixed to report true physical values — see the git history on `src/utils/post_run_analysis.py`).

### fig4 — compartment dynamics

![fig4_compartments](figures/fig4_compartments.png)

S/I/R trajectories per UDE, in real population counts, with total N overlaid (dashed). The conserving UDEs (`pure_prior`, `ude_parameter`, `ude_flow`) all sit right at the true population, ~10,000, throughout. `ude_derivs`' dashed N line balloons to **~43,600** (4.4× the true population) by day 100; the repair run caps that at **~24,500** — visibly better, but still 2.5× the true population, consistent with the "dampened, not fixed" reading in fig1's caption and the Results discussion above.

---

### (ignore this section) Note on the parameter-correcting UDE (earlier collapse, now fixed)

An earlier run had the parameter-correcting UDE collapse to a zero-epidemic minimum. Root cause (verified): the (then-looser) hard-bounded base R0 sat too hot (~2.6, which peaks ~day 32); to move the peak to day 51 on growth-only data the **mechanistic** fit shrank I0 and overshot into collapse (confirmed: it collapsed even with the NN frozen via `two_stage` — so it was not the NN suppressing beta). The process-correcting UDE escaped because its per-(t,z) flow correction can reshape the peak timing directly, whereas the parameter/mechanistic fit can only move R0 and I0. Fix: tighten the `sir_const` beta/gamma bounds to pin the base R0 near the true ~1.9 (`beta∈[0.32,0.36]`, `gamma∈[0.17,0.19]`).

#### (Ignore this section) Training-recipe notes (why the naive setup didn't fit)

Two obstacles had to be solved before the UDEs fit the incidence at all — neither is part of the hypothesis, both are prerequisites for a clean comparison:

1. **Prediction-scale mismatch.** `PredictFlow` returns `flow * t_scale`. With
   `time_scaling=max` (`t_scale≈100`) the predicted daily new cases were inflated ~100×,
   so the MSE-minimising solution was a *zero* epidemic. Fix: `time_scaling: none` in
   the data config (the observable is already a per-day incidence).
2. **Non-convex ignition/timing barrier.** With a free `I0≈0` and a wide/time-varying β, the optimizer overshoots R0 then collapses `I0→0` into the flat "predict-zero" minimum. Fix: `sir_const` prior — β/γ **hard-bounded tightly around the true values** and `I0` seeded from data, keeping every UDE in the correct basin so the NN learns the quad correction instead of fighting the mechanistic fit.

Correction mode is **additive** (`q + alpha·NN`), stable at every level; perturbative `q·(1+NN)` fits fine at flow/parameter level but makes the *derivative*-level ODE explode (the `(1+NN)` factor can flip sign), blowing past the solver `max_steps` — so additive is used everywhere for a consistent, integrable comparison.
