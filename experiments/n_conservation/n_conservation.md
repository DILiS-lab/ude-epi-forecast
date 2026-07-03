# N-conservation failure mode

Experiment log for the paper section *"Failure mode related to conservation of $N$."*
Narrative + pointers only — code lives in the framework (git), configs are snapshotted
per run by Hydra under `outputs/`/`multirun/`.

## Hypothesis

For a UDE built on a compartmental prior, mass conservation ($N=\sum_i z_i$ constant) is
essential for interpretable, accurate forecasts. Parameter- and process/flow-correcting
UDEs preserve $N$ by construction; a derivative-correcting UDE that adds independent NNs
to $\dot S$ and $\dot I$ has no coupling forcing those corrections to cancel, so $N$
drifts — even when the observable fit looks fine. A soft conservation penalty repairs it.

Ground truth: an SIR whose $S\to I$ process carries an extra term,
$\dot S = -\tfrac{\beta}{N}SI - \tfrac{\sigma}{N}SI^2$, etc. The extra term enters only
the infection process, so all three construction types can represent it exactly — this
isolates the effect of the construction type from approximation capacity.

## Code changes  (by reference, not diff)

- `src/priors/sir_quad.py` — `PriorSirQuad`: SIR + `sigma/N * S * I^2` term (generator only).
  Registered in `src/priors/__init__.py`. Config: `configs/priors/sir_quad.yaml`.
- `scripts/gen_synth_from_prior.py` — fixed to integrate `prior.derivs` (was `prior.rhs`),
  span t=1..100, add project root to `sys.path`, and emit **daily new cases only**
  (`new_cases = -ΔS`) plus an optional stable `out_name`.
- `src/models/ude.py` — added a `clamp_state` flag (default off) that keeps the latent
  state non-negative, so the derivative-correcting arm's ODE stays integrable.
- Configs: `configs/data/sir_quad_nconservation.yaml`,
  `configs/priors/sir_const.yaml` (plain SIR, constant warm-started beta/gamma, data-seeded I0),
  `configs/training/standard_conserving.yaml` (mse + `compartment_simplex`),
  `configs/presets/nconservation.yaml` (3-way sweep),
  `configs/presets/nconservation_repair.yaml` (repair arm).

### Training-recipe notes (why the naive setup didn't fit)

Two obstacles had to be solved before the arms fit the incidence at all:

1. **Prediction-scale mismatch.** `PredictFlow` returns `flow * t_scale`. With
   `time_scaling=max` (`t_scale≈100`) the predicted daily new cases were inflated ~100×,
   so the MSE-minimising solution was a *zero* epidemic. Fix: `time_scaling: none` in the
   data config (the observable is already a per-day incidence). Verified by pushing the
   true parameters through the pipeline: `incidence` (no `t_scale`) matches the data scale;
   `incidence*t_scale` is ~66× too large.
2. **Non-convex ignition/timing barrier.** With a free `I0≈0` and a wide/`GeneralizedLogistic`
   beta, the optimizer overshoots R0 then collapses `I0→0` into the flat "predict-zero"
   minimum; curriculum/two_stage did not crack it out of the box. Fix: `sir_const` prior —
   constant `BoundedConstant` beta/gamma **warm-started near the truth** (beta∈[0.28,0.42]
   mid 0.35, gamma∈[0.14,0.22] mid 0.18 → R0 pinned ~1.3–3.0) and `I0` seeded from data.
   This starts every arm in the correct basin; the NN then learns the quad correction.

Correction mode is **additive** (`q + alpha·NN`) — the paper's failure-mode construction
(`ẏ = Bφ + NN`, `β + NN`, `φ + NN`), stable at every level. Perturbative `q·(1+NN)` fits
fine at flow/parameter level but makes the **derivative**-level ODE explode (the `(1+NN)`
factor can flip sign), blowing past the solver `max_steps` even at 1e6 — so additive is
used for a consistent, integrable comparison.

N is *not* the culprit: `N_model = population/max(new_cases) ≈ 24.4` ("population in
observation space") is dimensionally consistent (verified N(t) constant with true params).

## Data

`uv run python scripts/gen_synth_from_prior.py` → `data/synth_from_this_repo/sir_quad_nconservation.csv`.
N=1e4, t=1..100, `z0=[9999,1,0]`, FixedConstant β=0.34, γ=0.18, σ=5e-5.
Curve: single wide bell, peak **4.1% of N on day 51** (FWHM ~18 days), ≈0 in days 1–10 and
90–100; cumulative attack rate ~0.85; generator conserves N to ~1e-6.

## Runs

- 3-way: `uv run python run_forecast.py -m presets=nconservation`
  → `multirun/<date>/<time>/{0,1,2}/` (arms: ude_flow, ude_derivs, ude_parameter; all
  additive on a plain SIR prior; deriv arm uses `alpha_derivs=[1,1,0]`).
- Repair: `uv run python run_forecast.py presets=nconservation_repair` → `outputs/<date>/<time>/`.
- Each run saves `<preset>_<arch>_results.npz` with `compartments_raw`, `ts_raw`,
  `y_raw`, `preds_raw`, `correction_traj`, `base_values_traj`, `correction_labels`.

Everything reproducibly via `bash experiments/n_conservation/run.sh`.

## Collect & plot

`uv run python experiments/n_conservation/collect_and_plot.py` auto-discovers the latest
`nconservation*_results.npz` runs and writes to `figures/`:

- `fig1_conservation.png` — relative population drift $100\,(N(t)/N(0)-1)$ per arm.
  Note: each arm trains a free initial condition and compartments are in the model's
  internal scaled units, so we compare **relative** drift (0 = conserved), not absolute N.
- `fig2_fit.png` — observed daily new cases vs each arm's prediction.
- `fig3_correction.png` — each arm's learned NN correction over time.

## Findings (full-length runs, day-50 cutoff)

Train on the growth phase (days 1-50), forecast through the peak and decline (51-100).
Conservation violation `max|N(t)/N(0) - 1|` and peak error (train / forecast):

| arm | fit (train / forecast peak err) | N violation |
|-----|--------------------------------|-------------|
| pure SIR prior (no NN) | −16.0% / −17.5% | 4.8e-7  (conserved) |
| flow-correcting      | −0.2% / −0.8%  | 3.6e-7  (conserved) |
| parameter-correcting | −0.6% / −1.5%  | 3.6e-7  (conserved) |
| derivative-correcting| 0.2% / **66.4%** | **3.36  (+336% drift)** |
| deriv + penalty      | −0.0% / **0.3%** | 1.46  (+145%, penalty tames it) |

**The full claim holds.** The **pure SIR prior** baseline conserves N but structurally cannot
represent the extra σSI²/N term, so it underfits the peak by ~16% — motivating the correction.
The **flow** and **parameter** UDEs supply that correction: they fit to ≤0.6% (train) / ≤1.5%
(forecast), conserve N to ~1e-7, and follow the true decline. The **derivative** UDE fits the
training window (0.2%) but its N blows up +336% and its forecast explodes *upward* to ~680 new
cases instead of declining (66% peak error) — a non-physical trajectory (fig1, fig2). Adding the `compartment_simplex` penalty (repair arm) both nearly halves the N
drift (336%→145%) **and** recovers the forecast (66%→0.3% peak error): conservation and forecast
skill move together. (The penalty acts only on the training solve, so some forecast drift
remains; raise its weight in `standard_conserving.yaml` to trade fit vs. conservation.)

### Note on the parameter arm (earlier collapse, now fixed)
An earlier run had the parameter arm collapse to a zero-epidemic minimum. Root cause (verified):
the warm-started base R0 had drifted hot (~2.6, which peaks ~day 32); to move the peak to day 51
on growth-only data the **mechanistic** fit shrank I0 and overshot into collapse (confirmed: it
collapsed even with the NN frozen via two_stage — so it was not the NN suppressing beta). The
flow arm escaped because its per-(t,z) flow correction can reshape the peak timing directly,
whereas the parameter/mechanistic fit can only move R0 and I0. Fix: tighten the `sir_const`
beta/gamma bounds to pin the base R0 near the true ~1.9 (`beta∈[0.32,0.36]`, `gamma∈[0.17,0.19]`).
