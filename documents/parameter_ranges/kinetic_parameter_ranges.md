# Kinetic parameter ranges from the literature

Source-of-truth table for the initialisation ranges of the kinetic parameters used by the
mechanistic priors in `src/priors/`.

**Purpose.** These ranges are hardcoded once and sampled at model initialisation; the optimiser
then fits the parameters to data. They are *not* Bayesian priors and not inference. The design
target is a deployable forecaster that needs no per-dataset tuning, so the ranges must be wide
enough that multi-start restarts find the right basin without a human in the loop. **The cost
asymmetry is the governing principle: a range that is too wide costs restarts, a range that is too
narrow costs the basin.** Where evidence is ambiguous, this file widens rather than chooses.

**Attribution.** Article metadata, abstracts and full text were retrieved from **PubMed** / PubMed
Central. DOI links are given for every entry and must be preserved if this table is copied or
republished.

**Verification status.** Every block carries a `verification:` field. `full-text` means the values
were checked against the article body (tables, Results, Methods). `abstract-only` means PubMed
Central holds no full-text body for that record, so the values rest on the abstract alone and could
not be cross-checked against the paper's own tables — a real risk, because two abstract/body
contradictions were found during verification (see `byrne2020bmjopen`). Current status: **24
full-text, 5 abstract-only** of 29 sources.

---

## 1. Scope and method

**Deployment envelope.** Acute, directly-transmitted respiratory and viral infections, spanning
multiple pathogens (SARS-CoV-2 and its variants, seasonal/pandemic/zoonotic influenza, SARS-CoV,
MERS-CoV, measles, RSV, adenovirus, rhinovirus, parainfluenza, Sudan ebolavirus), multiple
locations, and outbreak periods from 1889 to 2023. Ranges are deliberately wide enough to cover
this whole set. Anything outside it (vector-borne, sexually-transmitted, chronic infections) is
**out of scope** and these ranges will be wrong for it.

**Method — and its limits.** This is an *opportunistic survey*, not a systematic review. Retrieval
was via PubMed keyword and MeSH search plus targeted web search; there was no PRISMA protocol, no
dual extraction, and no guarantee of complete coverage. It is fit for choosing initialisation
ranges. It is **not** fit to cite as a systematic review.

Where possible, entries are **meta-analyses and systematic reviews** rather than primary fitting
papers, because those have already pooled heterogeneity properly and are far more transferable than
any single outbreak fit.

**Two tiers, by transferability.**

| Tier       | Parameters                                               | Where the value comes from                                                                     |
| ---------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Biological | `sigma`, `kappa`, `gamma`, `omega`, `prob_sym` | Hardcoded from this table. Properties of pathogen and host; stable across outbreaks.           |
| Contextual | `beta`, `beta_I`, `beta_A`, `beta_P`             | Hardcoded from this table as R₀ × `gamma` (§4.7); `beta_A`, `beta_P` as ratios to `beta_I` (§4.8). Wide, because they vary between deployments. |

`beta` is contact rate × transmissibility × intervention regime. It is the one parameter that
genuinely differs between the deployments this framework targets, so its init range is
deliberately wide: plausible R₀ × plausible `gamma`, from the R₀ entries below. The optimiser then
fits it to the incoming data. Deriving a per-dataset start from the observed early growth rate `r`
is a possible later refinement (§4.7), not the current design.

---

## 2. Units — read this before using any number

All rates in this file are **per day (1/day)**, in physical units.

This matches the codebase: `src/models/ude.py` multiplies the assembled `dzdt` by `t_scale`, and
integration runs over `ts_raw / t_scale`, so the kinetic models return physical per-day rates.
Because incidence is written `beta * S * I / N` with `N` transformed by the same target scaler as
`S` and `I`, the target scaling cancels — **`beta` is invariant to both the target scaler and the
population size.** One table therefore transfers across countries, regions, and reporting scales.

Three standing hazards:

1. **Time unit.** These are per-day rates. Weekly-aggregated input data breaks every one of them by
   a factor of 7, silently — the fit just converges somewhere wrong. The time unit must be a
   validated field on incoming data, not an assumption.
2. **Incidence convention.** Every rate here assumes frequency-dependent incidence `beta*S*I/N`.
   A paper using density-dependent `beta*S*I` reports `beta` in 1/(person·day), differing from ours
   by a factor of N. **Verification finding: not one source in this file states its incidence
   convention.** Four of the R₀ sources are reviews of a dimensionless quantity, and the two
   primary-modelling papers (`zhuang2020ijid`, `marziano2023eid`) have no compartmental incidence
   term at all — they are branching-process and renewal-equation estimators. So the literature
   cannot resolve frequency- vs density-dependence for us. This is why §4.7 never transfers a
   published `beta`: it builds the range as R₀ × `gamma` from the dimensionless R₀, which gives a
   `beta` in our frequency-dependent convention regardless of the source papers' convention.
3. **Basic vs effective R is the real comparability hazard.** `biggerstaff2014bmcid` explicitly
   pools R₀ and Rₑ into all five of its medians (its own stated limitation); `boelle2011influenza`
   argues none of its estimates is truly basic; `alimohamadi2020jpmph` by contrast *excluded* Rₑ
   studies. That distinction — not incidence convention — explains much of the 1.46 / 2.66 / 3.32
   spread between the R₀ sources.
4. **`source: assumed` is not evidence.** A large share of published parameter values were fixed
   from an earlier paper rather than estimated. Pooling those manufactures false consensus out of
   one upstream study. Only `source: fitted` and `source: pooled` entries should inform a range.

### Latent ≠ incubation, RNA shedding ≠ infectious

Two conversions that are routinely got wrong, and which materially change `sigma` and `gamma`:

- **`sigma = 1/latent period`, not `1/incubation period`.** Incubation is infection→symptoms; latent
  is infection→infectious. For SARS-CoV-2 and influenza the latent period is *shorter* than the
  incubation period, which is why presymptomatic transmission happens. So `1/incubation` is a
  **lower bound** on `sigma`, not an estimate of it. The right quantity is the *start* of
  infectiousness relative to symptom onset — He et al. via `byrne2020bmjopen` put it at
  **2.3 days (95% CI 0.8–3.0) before onset**. See §4.1 for why an earlier version of this file
  anchored on the wrong statistic.
- **`gamma = 1/infectious period`, and infectious period is much shorter than RNA shedding.**
  `cevik2021lancetmicrobe` found mean SARS-CoV-2 RNA shedding of 17.0 days in the upper respiratory
  tract but no culturable virus beyond day 9. Using the shedding figure would understate `gamma` by
  roughly a factor of two.

---

## 3. Part 1 — Evidence by source

Each block is self-contained (citation key inside), so a parser can glob all `yaml` fences in this
file and load them as a flat list of records without tracking Markdown structure.

### Provenance: what `source:` records

Every observation carries a `source:` field recording **how the number came to exist**. It is the
most load-bearing field in the file, because the kinds are not interchangeable evidence.

#### `fitted` — estimated from data within that study

The authors observed data and produced the estimate themselves. The study's own model structure,
setting, period and population all apply, so `model`, `incidence_convention` and `setting` must be
checked before comparing across entries. `zhuang2020ijid` is the cautionary example: same authors,
same method, same data, but R₀ comes out as 2.6 or 3.3 for Italy depending only on the assumed
start date of exponential growth.

#### `pooled` — a meta-analytic summary, not a measurement

The study did **not** observe the quantity. It collected estimates from other studies and combined
them statistically, almost always as a precision-weighted (inverse-variance) average. No single
patient, outbreak, or population sits behind a pooled value — it is a construct summarising a
literature, and it inherits every weakness of the studies feeding it.

Five consequences, all of which bear on how these numbers may legitimately be used:

**1. Fixed-effect and random-effects pooling give different answers.** Fixed-effect assumes one
true value that every study measures with noise. Random-effects assumes each study has its *own*
true value drawn from a distribution, and therefore yields wider intervals. `rai2020cegh` reports
both for the same 11 studies: 5.40 d (95% CI 5.19–5.61) fixed versus 5.19 d (4.37–6.02) random —
same data, interval nearly four times wider, and the authors explicitly recommend the random-effects
value. `rai2021jpublichealth` is a second worked example: fixed 5.12 (5.01–5.22) vs random 5.74
(5.18–6.30). Where an entry records `model: random-effects`, prefer it.

**2. The confidence interval is NOT the spread of plausible values.** This is the most likely way to
misuse this table — and an earlier version of §4.8 made exactly this mistake. A pooled CI describes
uncertainty *in the mean*, and it narrows as studies accumulate, no matter how variable the
underlying biology is. The quantity describing where a *new* observation would fall is the
**prediction interval**, and it is far wider. From `buitragogarcia2020plosmed`:

```
asymptomatic fraction    CI [0.17, 0.25]    prediction interval [0.03, 0.67]
```

An init range built from that CI would be roughly twenty times too narrow. Wherever
`prediction_interval` is recorded, **that is the field which should inform a range**, not `ci`.

**3. High heterogeneity can leave the pooled mean close to meaningless.** The `heterogeneity.I2`
field gives the percentage of between-study variance attributable to real differences rather than
chance; above ~75% is conventionally "considerable". This file carries values up to **I² = 99.4%**
(`alimohamadi2020jpmph`) and **98.8%** (`wu2022jamanetworkopen`). At those levels the included
studies are not measuring a common quantity, and the pooled number largely reflects which studies
met the inclusion criteria. `buitragogarcia2022plosmed` took the honest route and **declined to
report a pooled mean at all**, giving an IQR and prediction interval instead.

**4. Pooled estimates are not independent of one another.** The seven incubation-period entries in
§3.1 are not seven observations; they are seven re-analyses drawing on heavily overlapping sets of
primary studies. Computing quantiles across them would double-count the same underlying data and
produce a falsely tight range. Treat multiple pooled estimates of one quantity as *corroboration*,
never as sample size.

**5. Publication bias can halve a pooled estimate.** `dhungel2022ijerph` reports an LFK index of
6.76 (strong small-study effect) and a trim-and-fill bias-adjusted pooled R₀ of **1.82 (1.74–1.91)**
against its headline 2.66. `ma2021jamanetworkopen`'s Egger tests are significant and its authors
concede the asymptomatic percentage "might be overestimated". Where a bias-corrected estimate
exists it is recorded alongside the headline.

**A sub-distinction worth tracking.** Some pooled values summarise directly observed quantities —
incubation times, symptom status — and are relatively clean. Others, notably the R₀ meta-analyses,
pool numbers that were themselves *outputs of heterogeneous mechanistic models*. That is weaker
evidence: the pooling averages over modelling choices as well as over epidemiology. `source: literature-median` marks the weakest form, where the "pooling" is just the median of published
values with no variance model at all.

#### `assumed` — fixed from elsewhere, not evidence

The value was carried over from an earlier publication rather than estimated. It carries **zero
independent information**, and pooling such values manufactures apparent consensus out of a single
upstream source. Excluded from range-setting; recorded so a later reader does not mistake it for
evidence. `zhuang2020ijid`'s serial interval and `chan2024medrxiv`'s asymptomatic relative
infectiousness are the clearest examples.

---

### 3.1 Incubation and latent period (`sigma`)

#### Lessler et al. 2009, Lancet Infect Dis — nine respiratory viruses

The single most valuable entry for a cross-pathogen envelope: one consistent lognormal method
applied to nine pathogens.

```yaml
citation: lessler2009lancetid
authors: Lessler J, Reich NG, Brookmeyer R, Perl TM, Nelson KE, Cummings DAT
year: 2009
journal: Lancet Infectious Diseases
doi: 10.1016/S1473-3099(09)70069-6
pmid: "19393959"
pmc: PMC4327893
type: systematic-review
verification: full-text
n_studies: 38
setting: global
pathogen: multiple
time_unit: day
incidence_convention: n/a
method: Sartwell lognormal, singly interval-censored MLE, CIs by delta method
note: >
  Medians of pooled lognormal fits. These are incubation, NOT latent, periods -> 1/value is a
  LOWER bound on sigma. The block-level n_studies is a total across nine pathogens; individual
  rows rest on 1-9 studies and 11-157 observations, several single-study. The paper states:
  "For some diseases (adenovirus, human coronavirus, influenza B, parainfluenza, and rhinovirus)
  estimates are still based on one or two studies and fewer than 100 observations."
  The paper gives NO latent-period estimate; the sigma lower-bound inference is this file's.
locator: Results, per-pathogen subsections; method in Methods "Pooled analysis"
params:
  - {name: incubation_period, pathogen: adenovirus,        value: 5.6,  ci: [4.8, 6.3],   dispersion: 1.26, dispersion_ci: [1.13, 1.38], unit: day, source: pooled, n_studies: 1, n_obs: 14, caveat: single-experimental-study}
  - {name: incubation_period, pathogen: human-coronavirus, value: 3.2,  ci: [2.8, 3.7],   ci_type: credible, dispersion: 1.15, dispersion_ci: [1.07, 1.34], unit: day, source: pooled, n_studies: 1, n_obs: 13, caveat: "MLE did not converge; Bayesian estimate"}
  - {name: incubation_period, pathogen: SARS-CoV,          value: 4.0,  ci: [3.6, 4.4],   dispersion: 1.81, dispersion_ci: [1.67, 1.95], unit: day, source: pooled, n_studies: 9, n_obs: 157}
  - {name: incubation_period, pathogen: influenza-A,       value: 1.4,  ci: [1.3, 1.5],   dispersion: 1.51, dispersion_ci: [1.43, 1.60], unit: day, source: pooled, n_obs: 151}
  - {name: incubation_period, pathogen: influenza-A, analysis: sensitivity, value: 1.9, ci: [1.8, 2.0], dispersion: 1.22, dispersion_ci: [1.17, 1.29], unit: day, source: pooled, note: "excluding one influential study; a 36% shift"}
  - {name: incubation_period, pathogen: influenza-B,       value: 0.6,  ci: [0.5, 0.6],   dispersion: 1.51, dispersion_ci: [1.37, 1.64], unit: day, source: pooled, n_studies: 2, n_obs: 78, caveat: "both studies define onset as first fever; likely biased LOW"}
  - {name: incubation_period, pathogen: measles,           value: 12.5, ci: [11.8, 13.3], dispersion: 1.23, dispersion_ci: [1.18, 1.28], unit: day, source: pooled, n_studies: 8, n_obs: 55, caveat: "Results text gives CI 11.8-13.2; abstract gives 13.3"}
  - {name: incubation_period, pathogen: parainfluenza,     value: 2.6,  ci: [2.1, 3.1],   dispersion: 1.35, dispersion_ci: [1.16, 1.55], unit: day, source: pooled, n_studies: 2, n_obs: 11}
  - {name: incubation_period, pathogen: RSV,               value: 4.4,  ci: [3.9, 4.9],   dispersion: 1.24, dispersion_ci: [1.13, 1.35], unit: day, source: pooled, n_studies: 3, n_obs: 24}
  - {name: incubation_period, pathogen: rhinovirus,        value: 1.9,  ci: [1.4, 2.4],   dispersion: 1.68, dispersion_ci: [1.36, 2.01], unit: day, source: pooled, n_studies: 2, n_obs: 28}
```

The dispersion parameters make this the one entry that can be *sampled* rather than point-estimated.
The paper's own summary: all but SARS-CoV and rhinovirus are ≤1.51, which means "at least 90% of
cases will develop symptoms between half and twice the median."

Implied `1/incubation` spread: **0.08 /day (measles) to 1.67 /day (influenza B)**. Note the
influenza-B caveat — if that value is biased low, the true ceiling is nearer 0.5 /day from the
influenza-A sensitivity estimate.

#### Wu et al. 2022, JAMA Network Open — SARS-CoV-2 by variant

```yaml
citation: wu2022jamanetworkopen
authors: Wu Y, Kang L, Guo Z, Liu J, Liu M, Liang W
year: 2022
journal: JAMA Network Open
doi: 10.1001/jamanetworkopen.2022.28008
pmid: "35994285"
pmc: PMC9396366
type: meta-analysis
verification: full-text
n_studies: 142
n_subjects: 8112
setting: global
period_search: 2019-12 to 2022-02
period_data: "most studies Jan-Mar 2020; 76.1% China; 83.8% wild-type"
pathogen: SARS-CoV-2
time_unit: day
incidence_convention: n/a
heterogeneity: {I2: 98.8}
note: >
  Study-level range 1.80-18.87 days. `period_search` is the literature window, NOT the data period
  - the underlying data are heavily early-2020 and China-weighted. Highest I2 in this file.
locator: Results "Pooled Average Estimate"; variant strata Results + Fig 2; age/severity Fig 3-4
params:
  - {name: incubation_period, variant: overall,    value: 6.57, ci: [6.26, 6.88], unit: day, source: pooled}
  - {name: incubation_period, variant: wild-type,  value: 6.65, ci: [6.31, 6.99], unit: day, source: pooled, n_studies: 119, note: "most relevant row for an ancestral-lineage model"}
  - {name: incubation_period, variant: alpha,      value: 5.00, ci: [4.94, 5.06], unit: day, source: fitted, n_studies: 1, n_subjects: 6374, caveat: "single primary estimate, not pooled"}
  - {name: incubation_period, variant: beta,       value: 4.50, ci: [1.83, 7.17], unit: day, source: fitted, n_studies: 1, n_subjects: 10, caveat: "single study, n=10"}
  - {name: incubation_period, variant: delta,      value: 4.41, ci: [3.76, 5.05], unit: day, source: pooled, n_studies: 6, n_subjects: 2368}
  - {name: incubation_period, variant: omicron,    value: 3.42, ci: [2.88, 3.96], unit: day, source: pooled, n_studies: 5, n_subjects: 829}
  - {name: incubation_period, stratum: age-over-60,  value: 7.43, ci: [5.75, 9.11], unit: day, source: pooled}
  - {name: incubation_period, stratum: age-under-18, value: 8.82, ci: [8.19, 9.45], unit: day, source: pooled}
  - {name: incubation_period, stratum: nonsevere,    value: 6.99, ci: [6.07, 7.92], unit: day, source: pooled, n_studies: 5}
  - {name: incubation_period, stratum: severe,       value: 6.69, ci: [4.53, 8.85], unit: day, source: pooled, n_studies: 5}
```

#### McAloon et al. 2020, BMJ Open — full distribution, not just the mean

```yaml
citation: mcaloon2020bmjopen
authors: McAloon C, Collins A, Hunt K, Barber A, Byrne AW, Butler F, et al.
year: 2020
journal: BMJ Open
doi: 10.1136/bmjopen-2020-039652
pmid: "32801208"
pmc: PMC7430485
type: meta-analysis
verification: full-text
n_studies: 8
n_subjects: 1269
setting: international
pathogen: SARS-CoV-2
time_unit: day
incidence_convention: n/a
model: random-effects
heterogeneity: {I2_mu: 75, I2_sigma: 24}
note: >
  IMPORTANT: only mu and sigma carry genuine meta-analytic CIs. The intervals on mean/median/p95
  are MIN-MAX ENVELOPES obtained by substituting the bounds of mu and sigma one at a time - Table 2
  columns are literally headed Min/Max. Do not treat them as confidence intervals.
  n_subjects is this file's sum over Table 1, not stated in the paper.
  Study count is muddled in the paper (9 extracted, Backer excluded, 8 in final estimate).
locator: mu/sigma -> Results + Figs 1-2 forest plots; percentiles -> Table 2; inputs -> Table 1
params:
  - {name: incubation_lognormal_mu,    value: 1.63, ci: [1.51, 1.75], unit: dimensionless, source: pooled}
  - {name: incubation_lognormal_sigma, value: 0.50, ci: [0.46, 0.55], unit: dimensionless, source: pooled, caveat: "Conclusion section states 0.45-0.55; Results/abstract 0.46-0.55"}
  - {name: incubation_period_mean,     value: 5.8,  range_minmax: [5.0, 6.7],   unit: day, source: pooled, derived_from: [mu, sigma]}
  - {name: incubation_period_median,   value: 5.10, range_minmax: [4.53, 5.75], unit: day, source: pooled, derived_from: [mu, sigma]}
  - {name: incubation_period_p95,      value: 11.60, range_minmax: [9.49, 14.20], unit: day, source: pooled, derived_from: [mu, sigma], caveat: "Table 2 gives 11.60 (9.49-14.20); abstract gives 11.7 (9.7-14.2) and calls it a 95% CI"}
  - {name: incubation_lognormal_mu,    analysis: sensitivity, value: 1.58, ci: [1.51, 1.64], unit: dimensionless, source: pooled, note: "excluding Backer and Ma; I2 = 0% for both parameters"}
  - {name: incubation_lognormal_sigma, analysis: sensitivity, value: 0.47, ci: [0.42, 0.53], unit: dimensionless, source: pooled, note: "same sensitivity fit; implies mean 5.48, median 4.85"}
```

Derivation verified arithmetically: exp(1.63) = 5.10 = median; exp(1.63 + 0.50²/2) = 5.78 ≈ mean;
exp(1.63 + 1.645×0.50) = 11.6 = p95. The I²=0% sensitivity fit is arguably the better-behaved
estimate.

#### Rai et al. 2021, J Public Health

```yaml
citation: rai2021jpublichealth
authors: Rai B, Shukla A, Dwivedi LK
year: 2021
journal: Journal of Public Health (Z Gesundh Wiss)
doi: 10.1007/s10389-021-01478-1
pmid: "33643779"
pmc: PMC7901514
type: meta-analysis
verification: full-text
n_studies: 15
n_estimates: 16
n_subjects: 6300
setting: China-dominated
period: to 2020-03-31
pathogen: SARS-CoV-2
time_unit: day
incidence_convention: n/a
model: random-effects
heterogeneity: {I2: 95.2, I2_alt: 95.5, tau2: 1.12}
note: >
  setting is NOT global: "almost all studies for the incubation period have been taken from China
  and its different provinces; one study was from South Korea, and another one from Saudi Arabia."
  I2 is 95.2% in the abstract and 95.5% in Results - the paper contradicts itself.
  Egger's and Begg's tests non-significant (no small-study bias).
locator: Results "Summary statistics for meta-analysis" (Table 2 / forest plot)
params:
  - {name: incubation_period, value: 5.74, ci: [5.18, 6.30], unit: day, source: pooled, model: random-effects}
  - {name: incubation_period, value: 5.12, ci: [5.01, 5.22], unit: day, source: pooled, model: fixed-effects, note: "0.6 d lower with a CI ~5x narrower; second worked example of Provenance point 1"}
  - {name: incubation_period, scope: study-range, value_range: [3.90, 8.98], unit: day, source: pooled, note: "Ki n=7 to Xiao n=2555"}
```

#### Alene et al. 2021, BMC Infect Dis — incubation and serial interval together

The cleanest entry in §3.1: every recorded field verified with no corrections.

```yaml
citation: alene2021bmcid
authors: Alene M, Yismaw L, Assemie MA, Ketema DB, Gietaneh W, Birhan TY
year: 2021
journal: BMC Infectious Diseases
doi: 10.1186/s12879-021-05950-x
pmid: "33706702"
pmc: PMC7948654
type: meta-analysis
verification: full-text
n_studies: 28
setting: global
pathogen: SARS-CoV-2
time_unit: day
incidence_convention: n/a
model: random-effects (DerSimonian-Laird)
heterogeneity: {I2: null, note: "no numeric I2 reported anywhere in the paper; absence is correct"}
quality: "half of included studies were preprints; 73.9% of SI studies rated good quality"
note: >
  Serial interval (5.2 d) < incubation (6.5 d), which the paper's own Conclusion reads as evidence
  of substantial presymptomatic transmission. Note the two pools rest on largely DIFFERENT study
  sets (23 vs 14 of 28), so this is not a within-population paired comparison.
locator: Results "Pooled average estimate of serial interval and incubation period", Figs 2-3
params:
  - {name: serial_interval,   value: 5.2, ci: [4.9, 5.5], unit: day, source: pooled, n_studies: 23, n_pairs: 3924, study_range: [4.2, 7.5]}
  - {name: incubation_period, value: 6.5, ci: [5.9, 7.1], unit: day, source: pooled, n_studies: 14, n_subjects: 1453, study_range: [4.8, 9.0]}
```

#### Xu et al. 2023, BMC Medicine — generation time by variant

The file's best source of **ancestral-lineage** values, and the only one reporting intrinsic
generation time.

```yaml
citation: xu2023bmcmed
authors: Xu X, Wu Y, Kummer AG, Zhao Y, Hu Z, Wang Y, Liu H, Ajelli M, Yu H
year: 2023
journal: BMC Medicine
doi: 10.1186/s12916-023-03070-8
pmid: "37775772"
pmc: PMC10541713
type: meta-analysis
verification: full-text
n_studies: 147
n_records: 280
setting: global
pathogen: SARS-CoV-2
time_unit: day
incidence_convention: n/a
heterogeneity: {I2: ">80"}
note: >
  Progressive shortening of all time-to-event periods from ancestral through Omicron.
  The paper warns explicitly against substituting serial interval for generation time:
  the SI distribution "is generally symmetric and includes negative values", while the GT
  distribution "is generally skewed, and the support is strictly positive".
  It also defines GT as "a non-linear combination of the latent period ... and infectious period".
  China supplied 60.6% of incubation records; only 1 of 147 studies gave a precise exposure window.
locator: Results, per-outcome sections; forest plots Figs S1/S3/S5/S7
params:
  - {name: incubation_period, variant: ancestral,     value: 6.50, ci: [5.88, 7.12], unit: day, source: pooled}
  - {name: incubation_period, variant: alpha,         value: 4.92, ci: [4.53, 5.30], unit: day, source: pooled}
  - {name: incubation_period, variant: delta,         value: 4.63, ci: [4.11, 5.15], unit: day, source: pooled}
  - {name: incubation_period, variant: omicron-BA.1,  value: 3.49, ci: [3.13, 4.86], unit: day, source: pooled}
  - {name: incubation_period, variant: omicron-all,   value: 3.63, ci: [3.25, 4.02], unit: day, source: pooled}
  - {name: serial_interval,   variant: ancestral,     value: 4.82, ci: [4.50, 5.14], unit: day, source: pooled}
  - {name: serial_interval,   variant: delta,         value: 3.59, ci: [3.26, 3.92], unit: day, source: pooled}
  - {name: serial_interval,   variant: omicron-BA.1,  value: 3.21, ci: [2.94, 3.48], unit: day, source: pooled}
  - {name: serial_interval,   variant: omicron-BA.5,  value: 2.37, ci: [1.71, 3.04], unit: day, source: pooled}
  - {name: generation_time_realized, variant: ancestral,    value: 4.95, ci: [4.30, 5.61], unit: day, source: pooled}
  - {name: generation_time_realized, variant: alpha,        value: 4.35, ci: [3.91, 4.80], unit: day, source: pooled}
  - {name: generation_time_realized, variant: delta,        value: 3.65, ci: [3.25, 4.05], unit: day, source: pooled}
  - {name: generation_time_realized, variant: omicron-BA.1, value: 2.99, ci: [2.48, 3.49], unit: day, source: pooled}
  - {name: generation_time_intrinsic, variant: alpha,       value: 5.86, ci: [5.47, 6.26], unit: day, source: pooled, n_studies: 2}
  - {name: generation_time_intrinsic, variant: delta,       value: 5.67, ci: [3.79, 7.55], unit: day, source: pooled, n_studies: 2}
  - {name: generation_time_intrinsic, variant: omicron-BA.1, value: 6.84, ci: [5.72, 8.60], ci_type: credible, unit: day, source: fitted, n_studies: 1, caveat: "single Italian study; 'a pooled mean estimate was not warranted'"}
```

#### He, Yi & Zhu 2020, J Med Virol

```yaml
citation: he2020jmedvirol
authors: He W, Yi GY, Zhu Y
year: 2020
journal: Journal of Medical Virology
doi: 10.1002/jmv.26041
pmid: "32470164"
pmc: PMC7283745
type: meta-analysis
verification: abstract-only
setting: global
pathogen: SARS-CoV-2
period: early-2020
time_unit: day
incidence_convention: not-stated
note: >
  PMC holds NO full-text body for this record. Values transcribe exactly from the abstract but
  could not be cross-checked. Unverifiable: pooling model, what the "sensitivity analysis" varies,
  whether the quantities are jointly or independently estimated, n_studies, heterogeneity.
  The R0 CI (2.41-3.90) is implausibly narrow for a 2020 R0 meta-analysis and deserves scepticism.
  Not used as a load-bearing source anywhere in Part 2.
locator: Abstract only
params:
  - {name: R0,                    value: 3.15, ci: [2.41, 3.90],      unit: dimensionless, source: pooled}
  - {name: incubation_period,     value: 5.08, ci: [4.77, 5.39],      unit: day, source: pooled}
  - {name: asymptomatic_fraction, value: 0.46, ci: [0.1848, 0.7360], unit: fraction, source: pooled, caveat: "denominator and numerator definition unknown"}
```

---

### 3.2 Infectious period (`gamma`)

#### Cevik et al. 2021, Lancet Microbe — three coronaviruses

The key entry for `gamma`, and the one that prevents the most common error.

```yaml
citation: cevik2021lancetmicrobe
authors: Cevik M, Tate M, Lloyd O, Maraolo AE, Schafers J, Ho A
year: 2021
journal: Lancet Microbe
doi: 10.1016/S2666-5247(20)30172-5
pmid: "33521734"
pmc: PMC7837230
type: meta-analysis
verification: full-text
n_studies_sars_cov_2: 79
n_studies_sars_cov: 8
n_studies_mers: 11
setting: global
pathogen: [SARS-CoV-2, SARS-CoV, MERS-CoV]
time_unit: day
incidence_convention: n/a
model: random-effects
note: >
  RNA shedding OVERSTATES the infectious period. But the day-9 figure is thinner than it looks:
  only 11 of 79 studies attempted virus isolation, and the ceiling comes from five of them -
  "No live virus was isolated from any respiratory samples taken after day 8 of symptoms in three
  studies, or beyond day 9 in two studies". The authors' own operational recommendation is a
  better anchor: infectiousness "could be counted from symptom onset for 10 days in non-severe
  cases" (Discussion).
  Paper-internal inconsistency: abstract gives maximum stool shedding as 126 days, the
  Research-in-Context box says 35 days.
locator: shedding durations -> Results para 4; isolation studies -> Results "live virus"; 10-day recommendation -> Discussion para 1
params:
  - {name: rna_shedding_duration, site: upper-respiratory, pathogen: SARS-CoV-2, value: 17.0, ci: [15.5, 18.6], unit: day, source: pooled, n_studies: 43, n_subjects: 3229, caveat: NOT-an-infectious-period}
  - {name: rna_shedding_duration, site: lower-respiratory, pathogen: SARS-CoV-2, value: 14.6, ci: [9.3, 20.0],  unit: day, source: pooled, n_studies: 7, n_subjects: 260}
  - {name: rna_shedding_duration, site: stool,             pathogen: SARS-CoV-2, value: 17.2, ci: [14.4, 20.1], unit: day, source: pooled, n_studies: 13, n_subjects: 586}
  - {name: rna_shedding_duration, site: serum,             pathogen: SARS-CoV-2, value: 16.6, ci: [3.6, 29.7],  unit: day, source: pooled, n_studies: 2, n_subjects: 108, caveat: very-wide-CI}
  - {name: rna_shedding_duration, site: upper-respiratory, pathogen: MERS-CoV,   value: 15.3, ci: [11.6, 19.0], unit: day, source: pooled, n_studies: 3, n_subjects: 324}
  - {name: rna_shedding_duration, site: lower-respiratory, pathogen: MERS-CoV,   value: 16.3, ci: [13.8, 18.9], unit: day, source: pooled, n_studies: 4, n_subjects: 93}
  - {name: viable_virus_max_duration, pathogen: SARS-CoV-2, value: 9, unit: day, source: fitted, n_studies: 5, caveat: "day 8 in 3 studies, day 9 in 2; only 11 studies attempted isolation"}
  - {name: recommended_infectious_period, pathogen: SARS-CoV-2, value: 10, unit: day, source: fitted, note: "authors' operational recommendation for non-severe cases"}
  - {name: viral_load_peak_day, pathogen: SARS-CoV-2, value: [1, 7],   unit: day, source: fitted}
  - {name: viral_load_peak_day, pathogen: SARS-CoV,    value: [10, 14], unit: day, source: fitted}
  - {name: viral_load_peak_day, pathogen: MERS-CoV,    value: [7, 10],  unit: day, source: fitted}
  - {name: asymptomatic_clearance_faster, value: true, unit: boolean, source: fitted, n_studies: "5 of 6", note: "direct evidence that gamma_A > gamma_I; similar initial viral loads but faster clearance. Results: 'Faster viral clearance was observed in asymptomatic individuals in five of six studies'", caveat: "per Table 2, Hu compares against PRESYMPTOMATIC not symptomatic, and Zhang's asymptomatic vs symptomatic gap is 9.6 vs 9.7 d; the exception (Yongchen) is non-significant"}
```

#### Byrne et al. 2020, BMJ Open — infectious period by symptom class

```yaml
citation: byrne2020bmjopen
authors: Byrne AW, McEvoy D, Collins AB, Hunt K, Casey M, Barber A, et al.
year: 2020
journal: BMJ Open
doi: 10.1136/bmjopen-2020-039856
pmid: "32759252"
pmc: PMC7409948
type: scoping-review
verification: full-text
n_estimates: 65
n_studies: 48
period: to 2020-04-01
setting: global
pathogen: SARS-CoV-2
time_unit: day
incidence_convention: n/a
note: >
  CORRECTION FOUND IN VERIFICATION: the abstract says the asymptomatic infectious period is
  "6.5-9.5 days"; the paper's own Conclusion says "a median period of 4-9.5 days" and the figure
  6.5 appears NOWHERE in the body. An earlier version of this file recorded 6.5 from the abstract.
  This is the clearest demonstration in the file of why abstract-only extraction is risky.
  Pre-variant, pre-vaccine (search cut-off 1 April 2020).
  Hu's "infectious period" is first positive test -> two negative PCRs, i.e. the same
  repeat-diagnostic method the paper warns overstates infectiousness.
locator: asymptomatic IP -> Table 1 (T5) + Results + Conclusion; presymptomatic -> Table 2 (T3); 13.4 d -> Results; model-based -> Table 3
params:
  - {name: infectious_period, stratum: asymptomatic-at-diagnosis, value: 9.5, iqr: [3.5, 13.0], range: [1, 21], unit: day, source: narrative-range, n_subjects: 24, caveat: single-study-basis}
  - {name: infectious_period, stratum: never-symptomatic,         value: 6.0, iqr: [2.0, 12.0], unit: day, source: narrative-range, n_subjects: 19, note: "the 'true asymptomatic' median"}
  - {name: infectious_period, stratum: asymptomatic-normal-CT,    value: 4.0, range: [2.0, 15.0], unit: day, source: narrative-range, n_subjects: 7}
  - {name: infectious_period, stratum: symptomatic, via: "He et al.", value: 9.3, ci: [7.8, 10.0], unit: day, source: fitted, note: "2.3 d pre-onset + 7 d post-onset"}
  - {name: infectiousness_start_rel_onset, via: "He et al.", value: -2.3, ci: [-3.0, -0.8], unit: day, source: fitted, maps_to: "incubation minus latent", note: "THE correct statistic for deriving sigma; see 4.1"}
  - {name: infectiousness_peak_rel_onset, via: "He et al.", value: -0.7, ci: [-2.0, 0.2], unit: day, source: fitted}
  - {name: presymptomatic_transmission_fraction, via: "He et al.", value: 0.44, ci: [0.25, 0.69], unit: fraction, source: fitted}
  - {name: infectious_period, stratum: symptomatic, via: "Ma et al.", value: 5.0, iqr: [2, 9], range: [0, 24], unit: day, source: fitted, statistic: median, note: "Table 4 + Results: the REVIEWERS' calculation ('calculated from data presented within the paper'), as latent minus serial interval over 1155 cases; Ma et al. do not report it"}
  - {name: infectious_period, stratum: asymptomatic, via: "Ma et al.", value: 7.25, ci: [5.91, 8.69], unit: day, source: fitted, n_subjects: 49}
  - {name: latent_period_upper_limit, via: "Ma et al.", value: 2.52, unit: day, source: fitted}
  - {name: presymptomatic_infectious_period, value_range: ["<1", 4], central_tendency: 2.0, unit: day, source: narrative-range, note: "paper: 'cautiously approximating to 2 days, on average'; models use 0.5-2.4 d"}
  - {name: onset_to_two_negative_pcr, value: 13.4, ci: [10.9, 15.8], unit: day, source: pooled, n_studies: 15, model: random-effects, caveat: overstates-infectiousness}
  - {name: onset_to_discharge_or_death, value: 18.1, ci: [15.1, 21.0], unit: day, source: pooled, n_studies: 3, caveat: maximal-not-typical}
  - {name: infectious_period, scope: model-based-posteriors, value_range: [3, 20], unit: day, source: assumed, note: "Table 4 + Results. Li 3.45 (3.19-3.72); Lourenco 3-5; Zhu 12.5; Tuite 6-6.5 fixed; Lavezzo 2 fixed; Piccolomini 20 fixed", caveat: "Li's CI is 3.19-3.72 in Table 4 but 3.19-3.78 in a table footnote"}
  - {name: viable_virus_duration, via: "Wolfel et al.", value_range: [3, 8], p5_limit: 9.8, p5_ci: [8.5, 21.8], unit: day, source: fitted, note: "independent corroboration of the Cevik day-9 ceiling"}
```

Note on the `note:` wording: an earlier version said model-based parameters were "consistently"
shorter than repeat-diagnostic estimates. The paper says "often" — Zhu's posterior is 12.5 d and
Piccolomini fixes 20 d, both longer.

---

### 3.3 Asymptomatic fraction (`prob_sym = 1 - asymptomatic_fraction`)

**The spread in this section is a numerator artefact, not a denominator one.** Verification
established that five of the seven sources share essentially the same denominator (test-positive /
confirmed persons), and that the two endpoints of the apparent 15.6%–46% range — `he2021` and
`ma2021` — have *identical* denominators **and** identical numerator rules. What actually drives
the spread:

1. **Asymptomatic *at testing* vs *through follow-up*** — a factor of roughly 1.6–2.2, measured
   within the same patients: Yanes-Lane nursing-home 53.6% → 27.9%, obstetric 95.1% → 58.8%,
   Vò (Italy) 53.4% → 39.7%. `ma2021`, `he2021`, `shang2022` and `yu2022` all use the at-testing
   numerator and therefore **all overstate** the truly-asymptomatic fraction.
2. **Ascertainment/design** — a factor of 2–3, quantified by `buitragogarcia2022plosmed`:
   contact investigations 16% vs institutional screening 45%; information-bias risk alone moved
   screening estimates from 29% to 47%.
3. **Study mix, era and publication bias** — accounts for most of the residual `he2021`↔`ma2021` gap.

Restricting to sources with a valid "among all infections" numerator, the evidence converges much
more tightly than the raw spread suggests — around 19–31% asymptomatic, i.e. `prob_sym` ≈ 0.80.

#### Buitrago-Garcia et al. 2022, PLoS Medicine — living systematic review (update)

```yaml
citation: buitragogarcia2022plosmed
authors: Buitrago-Garcia D, Ipekci AM, Heron L, Imeri H, Araujo-Chaveron L, et al.
year: 2022
journal: PLoS Medicine
doi: 10.1371/journal.pmed.1003987
pmid: "35617363"
pmc: PMC9135333
type: living-systematic-review
verification: full-text
n_studies: 130
n_clusters: 141
setting: global
pathogen: SARS-CoV-2
period: to 2021-07
time_unit: n/a
incidence_convention: n/a
denominator: "RT-PCR-confirmed infections with documented follow-up; index cases subtracted in contact investigations"
numerator: "no symptoms THROUGHOUT follow-up (not at a single timepoint)"
note: >
  The methodologically strongest entry in 3.3, and the only defensible basis for prob_sym alongside
  buitragogarcia2020plosmed. Authors explicitly declined to pool: "Between-study heterogeneity was
  considerable, so we did not estimate a mean proportion of asymptomatic infections overall".
  Study design/setting explained only 16% of heterogeneity; publication date 4%; region 9%.
  Methods caveat: "We did not account for potential clustering of contacts" -> SAR CIs are
  anti-conservative. 5 of 8 SAR studies were high/unclear risk of information bias.
locator: fractions -> Results "Proportion of asymptomatic SARS-CoV-2" + Fig 2; SAR -> Results review question 2 + Figs 4-5
params:
  - {name: asymptomatic_fraction, subset: all-studies,          iqr: [0.14, 0.50], prediction_interval: [0.02, 0.90], unit: fraction, source: pooled, n_studies: 130}
  - {name: asymptomatic_fraction, subset: screened-populations, iqr: [0.20, 0.65], prediction_interval: [0.04, 0.94], unit: fraction, source: pooled, n_studies: 84}
  - {name: asymptomatic_fraction, subset: contact-tracing,      value: 0.19, ci: [0.15, 0.25], iqr: [0.08, 0.37], prediction_interval: [0.02, 0.70], unit: fraction, source: pooled, n_studies: 46, heterogeneity: {I2: 90}}
  - {name: asymptomatic_fraction, subset: contact-investigations, value: 0.16, ci: [0.09, 0.27], unit: fraction, source: pooled, n_studies: 13}
  - {name: asymptomatic_fraction, subset: outbreak-investigations, value: 0.20, ci: [0.15, 0.28], unit: fraction, source: pooled, n_studies: 33}
  - {name: asymptomatic_fraction, subset: screening-institutional, iqr: [0.26, 0.67], prediction_interval: [0.05, 0.93], unit: fraction, source: pooled, n_studies: 43}
  - {name: asymptomatic_fraction, subset: screening-low-info-bias,  value: 0.29, ci: [0.20, 0.42], unit: fraction, source: pooled, note: "vs 0.47 (0.37-0.57) for unclear/high bias, p=0.03"}
  - {name: relative_sar_asymptomatic_vs_symptomatic, value: 0.32, ci: [0.16, 0.64], prediction_interval: [0.11, 0.95], unit: risk-ratio, source: pooled, n_studies: 7, comparison: within-study, adjusted: false, outcome: "cumulative secondary attack rate among traced close contacts", maps_to: beta_A/beta_I}
  - {name: relative_sar_presymptomatic_vs_symptomatic, value: 1.00, ci: [0.37, 2.71], prediction_interval: [0.11, 9.12], unit: risk-ratio, source: pooled, n_studies: 4, maps_to: beta_P/beta_I}
  - {name: relative_sar_asymptomatic_vs_presymptomatic, value: 0.19, ci: [0.02, 1.46], unit: risk-ratio, source: pooled, n_studies: 1}
```

The relative SAR is the basis for `beta_A/beta_I`, but three stated caveats bias it **toward 1**,
so the true per-contact biological ratio is plausibly lower: symptomatic index cases isolate and
reduce contacts (depressing the denominator); some "asymptomatic" index cases were presymptomatic,
and presymptomatic transmission is *not* reduced (RR 1.00); and no clustering adjustment was made.
It is also a *cumulative attack-rate* ratio, not an instantaneous rate ratio — if the asymptomatic
infectious period is shorter, part of the 0.32 is already counted in `gamma_A`.

#### Buitrago-Garcia et al. 2020, PLoS Medicine — original version

```yaml
citation: buitragogarcia2020plosmed
authors: Buitrago-Garcia D, Egli-Gany D, Counotte MJ, Hossmann S, Imeri H, Ipekci AM, Salanti G, Low N
year: 2020
journal: PLoS Medicine
doi: 10.1371/journal.pmed.1003346
pmid: "32960881"
pmc: PMC7508369
type: living-systematic-review
verification: full-text
n_articles: 94
setting: global
pathogen: SARS-CoV-2
time_unit: n/a
incidence_convention: n/a
denominator: "RT-PCR-confirmed infections with documented follow-up"
numerator: "no symptoms at any point during follow-up"
model: "Mantel-Haenszel random effects (note: the 2022 update used Hartung-Knapp, so 0.35 and 0.32 are not strictly comparable)"
note: >
  Contains the ONLY directly-stated prob_sym value in this file - the authors do the subtraction
  themselves rather than leaving it to the reader.
locator: 20% -> Results para 1 + Abstract; stated prob_sym -> Discussion; SAR -> Results "Secondary attack rate" + Fig 5
params:
  - {name: symptomatic_fraction, value: 0.80, ci: [0.75, 0.83], unit: fraction, source: pooled, maps_to: prob_sym, note: "STATED BY THE AUTHORS: 'the proportion that will go on to develop symptoms can be derived by subtraction... we would estimate this fraction to be 80% (95% CI 75%-83%)'"}
  - {name: asymptomatic_fraction, subset: overall,               value: 0.20, ci: [0.17, 0.25], prediction_interval: [0.03, 0.67], unit: fraction, source: pooled, n_studies: 79}
  - {name: asymptomatic_fraction, subset: screened-and-followed, value: 0.31, ci: [0.26, 0.37], prediction_interval: [0.24, 0.38], unit: fraction, source: pooled, n_studies: 7}
  - {name: asymptomatic_fraction, subset: single-family-clusters, value: 0.34, ci: [0.26, 0.44], prediction_interval: [0.25, 0.45], unit: fraction, source: pooled, n_studies: 16}
  - {name: asymptomatic_fraction, subset: aggregated-close-contacts, value: 0.14, ci: [0.08, 0.23], prediction_interval: [0.02, 0.53], unit: fraction, source: pooled, n_studies: 9}
  - {name: asymptomatic_fraction, stratum: hospitalised-children, value: 0.27, ci: [0.22, 0.32], unit: fraction, source: pooled, n_studies: 10}
  - {name: asymptomatic_fraction, stratum: hospitalised-adults,   value: 0.11, ci: [0.06, 0.19], unit: fraction, source: pooled, n_studies: 15}
  - {name: asymptomatic_fraction, study: "Diamond Princess", value: 0.179, ci: [0.155, 0.202], ci_type: credible, unit: fraction, source: fitted, note: "right-censoring-adjusted Bayesian estimate; methodologically the cleanest single-study value"}
  - {name: relative_sar_asymptomatic_vs_symptomatic, value: 0.35, ci: [0.10, 1.27], unit: risk-ratio, source: pooled, n_studies: 5}
  - {name: relative_sar_presymptomatic_vs_symptomatic, value: 0.63, ci: [0.18, 2.26], unit: risk-ratio, source: pooled, n_studies: 2}
```

#### Ma et al. 2021, JAMA Network Open — largest sample

```yaml
citation: ma2021jamanetworkopen
authors: Ma Q, Liu J, Liu Q, Kang L, Liu R, Jing W, Wu Y, Liu M
year: 2021
journal: JAMA Network Open
doi: 10.1001/jamanetworkopen.2021.37257
pmid: "34905008"
pmc: PMC8672238
type: meta-analysis
verification: full-text
setting: global
pathogen: SARS-CoV-2
time_unit: n/a
incidence_convention: n/a
denominator: "RT-PCR-confirmed cases (77 studies, 19884 individuals)"
numerator: "asymptomatic AT TIME OF TESTING - presymptomatic included"
heterogeneity: {I2: 99}
publication_bias: "Egger test significant (tested p<.001; confirmed p=.02); authors concede the estimate 'might be overestimated'"
note: >
  NUMERATOR PROBLEM, not a denominator one. The authors define asymptomatic as "those who did not
  present any symptoms at the time of SARS-CoV-2 testing or diagnosis" and state that "patients who
  developed symptoms later were mistakenly classified as having asymptomatic infection in
  cross-sectional studies". So 40.5% is 1 - P(symptomatic at testing), NOT 1 - P(ever symptomatic).
  Do not feed it directly to prob_sym.
  The 0.25% figure is prevalence among all tested (95 studies / 29.78M) and is NOT an asymptomatic
  fraction. The 40.50% figure rests on 77 studies / 19884 individuals, a different analysis.
  No prediction intervals are reported anywhere in the paper.
locator: Results "Percentage of Asymptomatic Infections Among the Confirmed Population"
params:
  - {name: asymptomatic_fraction, denominator: confirmed-cases, value: 0.4050, ci: [0.3350, 0.4750], unit: fraction, source: pooled, n_studies: 77, n_subjects: 19884, caveat: at-testing-numerator}
  - {name: asymptomatic_fraction, denominator: confirmed, design: cross-sectional, value: 0.4447, unit: fraction, source: pooled, note: "vs cohort 0.4096 - the design artefact, quantified"}
  - {name: asymptomatic_fraction, denominator: confirmed, stratum: close-contacts,   value: 0.2694, ci: [0.0850, 0.4538], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, denominator: confirmed, stratum: pregnant-women,   value: 0.5411, ci: [0.3916, 0.6905], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, denominator: confirmed, stratum: travellers,       value: 0.5291, ci: [0.3608, 0.6973], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, denominator: confirmed, stratum: nursing-home,     value: 0.4753, ci: [0.3636, 0.5870], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, denominator: confirmed, stratum: hcw-inpatients,   value: 0.3001, ci: [0.2113, 0.3888], unit: fraction, source: pooled}
  - {name: prevalence_asymptomatic, denominator: all-tested, value: 0.0025, ci: [0.0023, 0.0027], unit: fraction, source: pooled, n_studies: 95, n_subjects: 29776306, caveat: NOT-an-asymptomatic-fraction}
```

#### He et al. 2021, J Med Virol

```yaml
citation: he2021jmedvirol
authors: He J, Guo Y, Mao R, Zhang J
year: 2021
journal: Journal of Medical Virology
doi: 10.1002/jmv.26326
pmid: "32691881"
pmc: PMC7404334
type: meta-analysis
verification: abstract-only
n_studies: 41
n_subjects: 50155
setting: global (>50% Chinese studies)
pathogen: SARS-CoV-2
period: to 2020-05-20
time_unit: n/a
incidence_convention: n/a
denominator: confirmed-cases
numerator: "asymptomatic at screening point - presymptomatic included"
note: >
  PMC holds no full-text body. Same denominator AND same numerator rule as ma2021 - the 2.6x gap
  between 15.6% and 40.5% is study mix and era, NOT a denominator difference.
  Internally inconsistent as an "among all infections" figure: applying its own 48.9%
  presymptomatic correction to its own 15.6% gives a truly-asymptomatic fraction of about 8%.
locator: Abstract only
params:
  - {name: asymptomatic_fraction, value: 0.156, ci: [0.101, 0.230], unit: fraction, source: pooled, caveat: at-testing-numerator}
  - {name: presymptomatic_share_of_initially_asymptomatic, value: 0.489, ci: [0.316, 0.662], unit: fraction, source: pooled, n_subjects: 180, n_studies: 10}
  - {name: asymptomatic_fraction, stratum: children, value: 0.277, ci: [0.164, 0.427], unit: fraction, source: pooled, n_subjects: 1152, n_studies: 11}
```

#### Shang et al. 2022, Vaccines — Omicron

```yaml
citation: shang2022vaccines
authors: Shang W, Kang L, Cao G, Wang Y, Gao P, Liu J, Liu M
year: 2022
journal: Vaccines
doi: 10.3390/vaccines10071049
pmid: "35891214"
pmc: PMC9321237
type: meta-analysis
verification: full-text
n_studies: 8
n_subjects: 7640
setting: global
pathogen: SARS-CoV-2
variant: omicron
period: 2021-11 to 2022-04
time_unit: n/a
incidence_convention: n/a
denominator: "Omicron-positive by sequencing or S-gene target failure"
numerator: "asymptomatic at time of testing - the paper states these 'include pre-symptomatic infection and truly asymptomatic infection'"
heterogeneity: {I2: 97.7}
note: >
  All 8 studies had median age <=40, so 32.4% is a young-skewed estimate. Studies with <100
  Omicron-positive individuals were excluded by design. No prediction interval reported.
  Raw study-level ranges the paper pooled: cross-sectional 7.9-61.0%, cohort 1.23-43.7%.
locator: Results 3.2 + Abstract; subgroups Results 3.3
params:
  - {name: asymptomatic_fraction, value: 0.3240, ci: [0.2530, 0.3951], unit: fraction, source: pooled, caveat: at-testing-numerator}
  - {name: asymptomatic_fraction, stratum: studies-median-age-under-20, value: 0.4375, ci: [0.3845, 0.4905], unit: fraction, source: pooled, note: "studies whose median age was <20, not individuals under 20"}
  - {name: asymptomatic_fraction, stratum: vaccine-coverage-over-80pct, value: 0.3593, ci: [0.2536, 0.4651], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, stratum: developing-countries, value: 0.3893, ci: [0.1975, 0.5811], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, stratum: developed-countries,  value: 0.2866, ci: [0.2069, 0.3663], unit: fraction, source: pooled}
  - {name: asymptomatic_fraction, analysis: sensitivity-exclude-low-quality, value: 0.3748, ci: [0.2779, 0.4716], unit: fraction, source: pooled}
```

#### Yu et al. 2022, J Med Virol — Omicron vs Delta

```yaml
citation: yu2022jmedvirol
authors: Yu W, Guo Y, Zhang S, Kong Y, Shen Z, Zhang J
year: 2022
journal: Journal of Medical Virology
doi: 10.1002/jmv.28066
pmid: "35961786"
pmc: PMC9538850
type: meta-analysis
verification: abstract-only
setting: global
pathogen: SARS-CoV-2
time_unit: n/a
incidence_convention: n/a
denominator: confirmed-cases
note: >
  CORRECTION FOUND IN VERIFICATION: an earlier version of this file called the Omicron/Delta gap a
  "direct within-study variant contrast". It is NOT. These are two separately pooled meta-analyses
  over DISJOINT study sets covering different calendar windows - Omicron studies from 2021-11 to
  2022-04, Delta studies from 2020-10 to 2022-06. Era, vaccination coverage, testing policy and
  study mix are fully confounded with variant. It shares none of the bias-cancelling property of a
  genuine within-study comparison, and has been demoted from the 4.6 rationale accordingly.
  PMC holds no full-text body. Studies with <50 patients excluded.
locator: Abstract only
params:
  - {name: asymptomatic_fraction, variant: omicron, value: 0.255, ci: [0.170, 0.382], unit: fraction, source: pooled, caveat: "disjoint study set from the Delta row"}
  - {name: asymptomatic_fraction, variant: delta,   value: 0.084, ci: [0.044, 0.162], unit: fraction, source: pooled, caveat: "disjoint study set from the Omicron row"}
  - {name: nonsevere_fraction, variant: omicron, value: 0.979, ci: [0.971, 0.987], unit: fraction, source: pooled}
  - {name: nonsevere_fraction, variant: delta,   value: 0.914, ci: [0.870, 0.960], unit: fraction, source: pooled}
```

#### Yanes-Lane et al. 2020, PLoS One — congregate settings

```yaml
citation: yaneslane2020plosone
authors: Yanes-Lane M, Winters N, Fregonese F, Bastos M, Perlman-Arrow S, Campbell JR, Menzies D
year: 2020
journal: PLoS One
doi: 10.1371/journal.pone.0241536
pmid: "33141862"
pmc: PMC7608887
type: meta-analysis
verification: full-text
n_studies: 28
setting: global, congregate-settings
pathogen: SARS-CoV-2
time_unit: n/a
incidence_convention: n/a
denominator: "persons testing positive in populations screened systematically regardless of symptoms"
note: >
  DO NOT generalise these strata to a population prob_sym prior. The authors are emphatic:
  "population groups with unique characteristics that may not be generalizable to the general
  population". The obstetric 59% in particular reflects universal admission screening of a young,
  healthy, pre-selected population. Only the "through follow-up" strata have a valid numerator.
  The at-testing/through-follow-up PAIRS are the most valuable thing here: they quantify the
  cross-sectional inflation factor directly, within the same patients.
locator: Table 4; narrative ranges in Results
params:
  - {name: asymptomatic_fraction, stratum: nursing-home-residents, timing: at-testing,      value: 0.536, ci: [0.420, 0.647], unit: fraction, source: pooled, n_studies: 5, heterogeneity: {I2: 40}, caveat: at-testing-numerator}
  - {name: asymptomatic_fraction, stratum: nursing-home-residents, timing: through-followup, value: 0.279, ci: [0.130, 0.498], unit: fraction, source: pooled, n_studies: 4, heterogeneity: {I2: 84}}
  - {name: asymptomatic_fraction, stratum: obstetric, timing: at-testing,      value: 0.951, ci: [0.451, 0.998], unit: fraction, source: pooled, n_studies: 5, heterogeneity: {I2: 92}, caveat: at-testing-numerator}
  - {name: asymptomatic_fraction, stratum: obstetric, timing: through-followup, value: 0.588, ci: [0.488, 0.681], unit: fraction, source: pooled, n_studies: 3, heterogeneity: {I2: 0}}
  - {name: asymptomatic_fraction, stratum: nursing-home-staff, timing: at-testing, value: 0.469, ci: [0.306, 0.630], unit: fraction, source: pooled, n_studies: 4, heterogeneity: {I2: 0}}
  - {name: asymptomatic_fraction, study: "Lavezzo, Vo' Italy whole-town", timing: at-testing, value: 0.534, unit: fraction, source: fitted, note: "best population-representative datapoint in the paper"}
  - {name: asymptomatic_fraction, study: "Lavezzo, Vo' Italy whole-town", timing: through-followup, value: 0.397, unit: fraction, source: fitted}
```

The obstetric pair (95.1% → 58.8%) and the nursing-home pair (53.6% → 27.9%) are the cleanest
available measurements of how much the at-testing numerator inflates an asymptomatic fraction.

---

### 3.4 Presymptomatic transmission (`kappa`)

No dedicated source. The `kappa` evidence lives in `byrne2020bmjopen` (§3.2): the presymptomatic
infectious period and, via He et al., the presymptomatic share of transmission. `chan2024medrxiv`
(§3.7) supplies the influenza estimate. An earlier version carried `caseybryars2021bmjopen` here;
it was removed after human verification (see §6).

---

### 3.5 Waning immunity (`omega`)

#### COVID-19 Forecasting Team 2023, The Lancet

```yaml
citation: covid19forecasting2023lancet
authors: COVID-19 Forecasting Team
year: 2023
journal: The Lancet
doi: 10.1016/S0140-6736(22)02465-5
pmid: "36930674"
pmc: PMC9998097
type: meta-analysis
verification: full-text
n_studies: 65
n_countries: 19
setting: global
pathogen: SARS-CoV-2
period: to 2022-09
time_unit: week
incidence_convention: n/a
interval_type: "95% uncertainty intervals from Bayesian meta-regression (NOT frequentist CIs)"
waning_shape: "monotone non-increasing spline in logit space (MR-BRT), 6-8 internal knots; NO parametric decay function, NO half-life, and the word exponential never appears"
immunity_type: "natively LEAKY - the pooled quantities are hazard ratios, incidence rate ratios, relative risks and odds ratios, converted to protection as 1 - effect size"
note: >
  Protection against REINFECTION is the quantity omega governs; protection against severe disease
  stays high for all variants and is NOT the relevant curve.
  Authors' own data limitation: "few data are available beyond a period of 40 weeks after the
  initial infection" - the 80-week point is weakly identified (UI 18.8-81.7).
locator: Results, "When evaluating protection against re-infection as a function of time since infection..."; pooled estimates Results para 4
params:
  - {name: protection_vs_reinfection, variant: ancestral-alpha-delta, at_weeks: 4,  value: 0.852, ui: [0.608, 0.960], unit: fraction, source: pooled}
  - {name: protection_vs_reinfection, variant: ancestral-alpha-delta, at_weeks: 40, value: 0.786, ui: [0.498, 0.936], unit: fraction, source: pooled}
  - {name: protection_vs_reinfection, variant: ancestral-alpha-delta, at_weeks: 80, value: 0.555, ui: [0.188, 0.817], unit: fraction, source: pooled, caveat: "scarce data beyond 40 weeks"}
  - {name: protection_vs_reinfection, variant: omicron-BA.1, at_weeks: 40, value: 0.361, ui: [0.244, 0.513], unit: fraction, source: pooled}
  - {name: protection_vs_reinfection, variant: omicron-BA.1, at_weeks: pooled-all-times, value: 0.453, ui: [0.173, 0.761], unit: fraction, source: pooled, caveat: "NOT a time-zero value; pooled across all times since infection"}
  - {name: protection_vs_reinfection, variant: omicron-BA.2, at_weeks: 4,  value: 0.854, ui: [0.740, 0.911], unit: fraction, source: pooled, n_studies: 2}
  - {name: protection_vs_reinfection, variant: omicron-BA.2, at_weeks: 40, value: 0.370, ui: [0.235, 0.422], unit: fraction, source: pooled, n_studies: 2, note: "an independent second Omicron-era waning curve"}
  - {name: protection_vs_symptomatic, variant: ancestral-alpha-delta, at_weeks: 40, value: 0.784, ui: [0.561, 0.905], unit: fraction, source: pooled}
  - {name: protection_vs_symptomatic, variant: omicron-BA.1, at_weeks: 40, value: 0.377, ui: [0.228, 0.541], unit: fraction, source: pooled}
  - {name: protection_vs_severe, variant: ancestral-alpha-delta, at_weeks: 40, value: 0.902, ui: [0.697, 0.975], unit: fraction, source: pooled, caveat: NOT-the-omega-curve}
  - {name: protection_vs_severe, variant: omicron-BA.1, at_weeks: 40, value: 0.889, ui: [0.847, 0.909], unit: fraction, source: pooled, caveat: NOT-the-omega-curve}
```

**Derived waning rates.** Every conversion below is *this file's*, not the source's — the paper
reports no rate and its fitted curve is a monotone spline, not an exponential. Fitting
`P(t) = exp(-omega*t)` with `P(0) = 1`:

| Anchor                                                      | Implied`omega` (/day)           | Mean duration |
| ----------------------------------------------------------- | --------------------------------- | ------------- |
| Pre-Omicron, 4 wk (85.2%)                                   | 5.7e-3                            | 175 d         |
| Pre-Omicron, 40 wk (78.6%)                                  | 8.6e-4                            | 1163 d        |
| Pre-Omicron, 80 wk (55.5%)                                  | 1.05e-3                           | 952 d         |
| Pre-Omicron, 4→40 wk two-point                             | 3.2e-4                            | 3125 d        |
| Pre-Omicron, 40→80 wk two-point                            | 1.24e-3                           | 806 d         |
| Pre-Omicron, 3-point log-linear LS,**free intercept** | **8.1e-4 with P(0) = 0.91** | 1235 d        |
| Omicron BA.1, 40 wk (36.1%)                                 | 3.6e-3                            | 275 d         |
| Omicron BA.2, 4→40 wk two-point                            | 3.3e-3                            | 303 d         |

The factor-of-18 spread across pre-Omicron anchors is the point: the curve is **not** a single
exponential from full protection. A free-intercept fit says initial protection is ~91%, not 100%,
so anchoring at a single time silently charges the missing ~10–15% to waning. The Omicron end is
in much better shape — the BA.2 pair independently reproduces the BA.1 value to within 10%.

§4.5 therefore spans the whole derived set rather than choosing one reading.

---

### 3.6 R₀ and transmission rate

#### Biggerstaff et al. 2014, BMC Infect Dis — influenza across a century

```yaml
citation: biggerstaff2014bmcid
authors: Biggerstaff M, Cauchemez S, Reed C, Gambhir M, Finelli L
year: 2014
journal: BMC Infectious Diseases
doi: 10.1186/1471-2334-14-480
pmid: "25186370"
pmc: PMC4169819
type: systematic-review
verification: full-text
n_studies: 111
setting: global
pathogen: influenza
time_unit: n/a
incidence_convention: n/a
r_type: "MIXED basic and effective R - the paper's own stated limitation #1: 'we combined estimates for the basic and effective reproductive numbers when presenting the median estimates'"
note: >
  These are MEDIANS OF PUBLISHED ESTIMATES with no variance model - the IQR is the spread of the
  literature, not an uncertainty interval. Hence source: literature-median.
  All five headline values are COMMUNITY-setting medians; confined-setting medians are much higher.
  The paper reports NO latent-period and NO infectious-period estimates - only the generation
  times that included studies ASSUMED as inputs, which must not be read as estimates.
  Seasonal R is 1.28 in the Table 5 footer but 1.27 in Results and twice in the Discussion.
locator: per-pandemic Tables 1-5 footers + Results per-pandemic sections; zoonotic Table 6
params:
  - {name: R0, context: pandemic-1918, setting: community, value: 1.80, iqr: [1.47, 2.27], unit: dimensionless, source: literature-median, n_estimates: 51, n_studies: 24}
  - {name: R0, context: pandemic-1957, setting: community, value: 1.65, iqr: [1.53, 1.70], unit: dimensionless, source: literature-median, n_estimates: 7, n_studies: 6}
  - {name: R0, context: pandemic-1968, setting: community, value: 1.80, iqr: [1.56, 1.85], unit: dimensionless, source: literature-median, n_estimates: 7, n_studies: 4}
  - {name: R0, context: pandemic-2009, setting: community, value: 1.46, iqr: [1.30, 1.70], unit: dimensionless, source: literature-median, n_estimates: 78, n_studies: 57}
  - {name: R0, context: seasonal, setting: community, value: 1.28, value_alt: 1.27, iqr: [1.19, 1.37], unit: dimensionless, source: literature-median, n_estimates: 47, n_studies: 24, caveat: "1.28 in Table 5, 1.27 in Results and Discussion"}
  - {name: R0, context: zoonotic-novel, value: 0.34, iqr: [0.05, 0.98], unit: dimensionless, source: literature-median, n_estimates: 6, n_studies: 4, note: "4 of 6 estimates <1; natural LOWER anchor for a broad R0 prior"}
  - {name: R0, context: pandemic-1918, setting: confined, value: 3.82, iqr: [2.68, 4.84], unit: dimensionless, source: literature-median}
  - {name: R0, context: pandemic-2009, setting: confined, value: 1.96, iqr: [1.50, 2.23], unit: dimensionless, source: literature-median}
  - {name: generation_time, context: pandemic-1918, value: 3.3, value_range: [1.5, 6], unit: day, source: assumed, caveat: "ASSUMED input to the R calculations, not an estimate"}
  - {name: generation_time, context: pandemic-2009, value: 2.8, value_range: [1.9, 7], unit: day, source: assumed, caveat: assumed-input}
  - {name: generation_time, context: seasonal, value: 3.0, value_range: [2.0, 7.0], unit: day, source: assumed, caveat: assumed-input}
```

#### Dhungel et al. 2022, IJERPH — COVID-19 R₀, and a warning

```yaml
citation: dhungel2022ijerph
authors: Dhungel B, Rahman MS, Rahman MM, Bhandari AKC, Le PM, Biva NA, Gilmour S
year: 2022
journal: Int J Environ Res Public Health
doi: 10.3390/ijerph191811613
pmid: "36141893"
pmc: PMC9517346
type: meta-analysis
verification: full-text
n_studies: 151
n_in_metaanalysis: 81
n_countries: 73
setting: global
pathogen: SARS-CoV-2
period: 2019-12 to 2020-09
time_unit: n/a
incidence_convention: not-stated
model: random-effects (REML)
publication_bias: {LFK_index: 6.76, interpretation: "strong small-study effect, confirmed by funnel and Doi plots"}
note: >
  The authors' conclusion is stronger than a caveat: "We recommend that the basic reproduction
  number not be used as policy tools or to inform the public about the current state of pandemics...
  This renders this fundamental property of infectious diseases effectively useless for informing
  policy" and "they should be deprecated".
  study_range is within the 81 meta-analysed studies only; the 76 narratively-synthesised studies
  include an R0 of 14.8 (Diamond Princess), so the true literature range is wider.
locator: pooled -> Results para 3 + Abstract; trim-and-fill -> Results/Discussion; recommendation -> Conclusions
params:
  - {name: R0, value: 2.66, ci: [2.41, 2.94], unit: dimensionless, source: pooled, study_range: [0.4, 12.58]}
  - {name: R0, analysis: trim-and-fill-bias-adjusted, value: 1.82, ci: [1.74, 1.91], unit: dimensionless, source: pooled, note: "the headline estimate falls by ~30% under publication-bias correction - the single strongest number in this file for the argument that literature R0 should not be transferred"}
  - {name: R0, analysis: exclude-studies-below-1, value: 2.92, ci: [2.70, 3.16], unit: dimensionless, source: pooled}
  - {name: R0, stratum: method-exponential-growth, value: 3.06, unit: dimensionless, source: pooled}
  - {name: R0, stratum: method-compartmental,      value: 2.99, unit: dimensionless, source: pooled}
  - {name: R0, stratum: location-USA,    value: 4.09, unit: dimensionless, source: pooled}
  - {name: R0, stratum: location-Africa, value: 1.94, unit: dimensionless, source: pooled}
```

#### Alimohamadi et al. 2020, J Prev Med Public Health

```yaml
citation: alimohamadi2020jpmph
authors: Alimohamadi Y, Taghdir M, Sepandi M
year: 2020
journal: Journal of Preventive Medicine and Public Health
doi: 10.3961/jpmph.20.076
pmid: "32498136"
pmc: PMC7280807
type: meta-analysis
verification: full-text
n_studies: 23
n_records: 29
setting: China
pathogen: SARS-CoV-2
period: 2019-12 to 2020-02
time_unit: n/a
incidence_convention: not-stated
r_type: "R0 only - studies reporting the EFFECTIVE reproduction number were excluded"
heterogeneity: {I2: 99.4, I2_alt: 99.3, tau2: 1.72}
note: >
  setting is NOT global: "All the studies included in the meta-analysis were conducted in 2020 in
  China" and "Our review was restricted to Chinese articles."
  Part of the gap between this 3.32 and dhungel2022's 2.66 is China-vs-world, not methodological
  disagreement. But this is the cleanest R0-only source of the three, which also pushes it higher.
  Meta-regression: model type had NO significant effect on heterogeneity (p=0.81) - a useful
  counterpoint to dhungel2022's method-subgroup spread.
locator: Results "Pooled Estimation..." + Abstract
params:
  - {name: R0, value: 3.32, ci: [2.81, 3.82], unit: dimensionless, source: pooled, study_range: [1.90, 6.49], study_mean_sd: [3.38, 1.40]}
```

#### Guerra et al. 2017, Lancet Infect Dis — measles

```yaml
citation: guerra2017lancetid
authors: Guerra FM, Bolotin S, Lim G, Heffernan J, Deeks SL, Li Y, Crowcroft NS
year: 2017
journal: Lancet Infectious Diseases
doi: 10.1016/S1473-3099(17)30307-9
pmid: "28757186"
pmc: null
type: systematic-review
verification: abstract-only
n_studies: 18
n_estimates: 58
setting: global
pathogen: measles
time_unit: n/a
incidence_convention: n/a
note: >
  NO PMC ID - not retrievable through PubMed Central, and the stratified medians are behind the
  Lancet paywall. The only entry in this file that cannot be verified by any available route.
  The 12-18 figure is a value the authors CITE FROM OTHERS AND THEN ARGUE AGAINST, not their
  estimate. The actual spread is recorded below secondhand.
  Authors recommend locally-derived R0 over literature transfer - the reason 4.7's range is wide.
locator: Abstract only; stratified medians unavailable
params:
  - {name: R0, value_range_commonly_cited: [12, 18], unit: dimensionless, source: assumed, caveat: "the figure the authors argue against (abstract: 'R0 estimates vary more than the often cited range of 12-18'); 'derived from a single study taking early data in England and New York' is dynamice2025pgph's wording, not Guerra's"}
  - {name: R0, value_range: [1.43, 770], unit: dimensionless, source: pooled, provenance: secondhand, via: "dynamice2025pgph introduction", caveat: "reported by a citing paper, not read from Guerra directly"}
```

#### DynaMICE team 2025, PLOS Glob Public Health — measles R₀ from 172 serosurveys

Open-access replacement for the unfetchable Guerra entry, and it **contradicts the textbook range**.

```yaml
citation: dynamice2025pgph
year: 2025
journal: PLOS Global Public Health
doi: 10.1371/journal.pgph.0006731
pmid: "42467715"
pmc: PMC13378968
type: primary-modelling
verification: full-text
n_studies: 172
n_countries: 57
setting: low-and-middle-income countries
period: 1963-2019
pathogen: measles
time_unit: n/a
incidence_convention: not-stated
model: "DynaMICE age-structured compartmental model fitted to age-specific seroprevalence by MCMC"
note: >
  Only 12.8% of median estimates fall in the commonly cited 12-18 band; 75.0% fall BELOW 12 and
  12.2% above 18. Children-only surveys give a median of 13.2 vs 5.19 when adults are included,
  so the classic 12-18 figure is partly a sampling artefact.
  This entry is why 4.7's broad ceiling was raised: measles R0 reaches 147, not 18.
locator: Results "Posterior R0 estimates" + Fig 1; period strata Results "Factors associated with R0"; priors Table 1
params:
  - {name: R0, statistic: range, value_range: [0.93, 147], ci_low: [0.70, 1.00], ci_high: [76.5, 208], ci_type: credible, unit: dimensionless, source: fitted}
  - {name: R0, stratum: survey-pre-1990,  value: 8.99, iqr_width: 10.4, unit: dimensionless, source: fitted}
  - {name: R0, stratum: survey-1991-2000, value: 12.8, iqr_width: 14.0, unit: dimensionless, source: fitted}
  - {name: R0, stratum: survey-2001-2010, value: 4.48, iqr_width: 3.62, unit: dimensionless, source: fitted}
  - {name: R0, stratum: survey-2011-2019, value: 5.17, iqr_width: 3.73, unit: dimensionless, source: fitted}
  - {name: R0, stratum: children-only-surveys,   value: 13.2, iqr_width: 11.6, unit: dimensionless, source: fitted}
  - {name: R0, stratum: children-and-adults,     value: 5.19, iqr_width: 4.42, unit: dimensionless, source: fitted}
  - {name: incubation_period, pathogen: measles, value: 14, unit: day, source: assumed, note: "model assumption, not an estimate"}
  - {name: immunity_duration, pathogen: measles, value: lifelong, unit: n/a, source: assumed, note: "implies omega = 0 for measles"}
  - {name: R0_prior, pathogen: measles, distribution: log-normal, value: 13.1, percentiles_5_95: [5.44, 31.8], unit: dimensionless, source: assumed, via: guerra2017lancetid, note: "a published precedent for hardcoding a prior distribution over a kinetic parameter - exactly the exercise this file performs"}
```

#### Boëlle et al. 2011, Influenza Other Respir Viruses — H1N1pdm09

```yaml
citation: boelle2011influenza
authors: Boelle PY, Ansart S, Cori A, Valleron AJ
year: 2011
journal: Influenza and Other Respiratory Viruses
doi: 10.1111/j.1750-2659.2011.00234.x
pmid: "21668690"
pmc: PMC4942041
type: review
verification: full-text
n_studies: 37
setting: global (20 countries)
pathogen: influenza-A-H1N1pdm09
period: 2009
time_unit: day
incidence_convention: not-stated
r_type: "the authors state none of these is truly BASIC: 'adults over 50 years of age were less susceptible... making this assumption incorrect'"
note: >
  Paper-internal contradiction on the SI CI - Results and Abstract give [2.4, 3.6], the Discussion
  gives [2.7, 3.3] for the same weighted mean.
  The R0=1.5 figure carries TWO selection conditions, not one: under-reporting accounted for AND
  generation time close to 3 days. The GT restriction does at least as much work - changing the
  assumed GT alone moves R0 from 3.1 to 2.2, 3.4 to 1.9, and 2.0 to 1.4.
locator: SI -> Results "Serial intervals and generation times"; R0 -> Results "Reproduction numbers"; Tables 1-2
params:
  - {name: serial_interval, value: 3.0, ci: [2.4, 3.6], ci_alt: [2.7, 3.3], unit: day, source: pooled, n_studies: 13, method: household-contact}
  - {name: serial_interval, value: 2.6, unit: day, source: pooled, note: "adjusted for tertiary transmission"}
  - {name: serial_interval, value_range: [1.9, 4.4], unit: day, source: pooled, method: model-based, n_studies: 4, caveat: "an earlier version recorded an upper bound of 6.0; that figure is the REVIEWERS' OWN CORRECTION for a Canadian SEIR study, not a published estimate"}
  - {name: serial_interval, pathogen: seasonal-influenza, value_range: [2.6, 3.6], ci_low: [2.1, 3.0], ci_high: [2.9, 4.3], unit: day, source: pooled, n_studies: 2, note: "the pre-2009 household evidence the authors treat as best prior"}
  - {name: R0, setting: community, value: 1.6, value_range: [1.1, 3.1], unit: dimensionless, source: literature-median, n_studies: 24, caveat: "an earlier version recorded 1.2-3.1 from the abstract; Results gives 1.1-3.1 with median 1.6. Netherlands estimate was 0.5, below the stated bound"}
  - {name: R0, value: 1.5, value_range: [1.2, 2.3], unit: dimensionless, source: literature-median, conditions: [under-reporting-accounted, generation-time-near-3-days]}
  - {name: R0, context: pandemic-1889, value: 2.1, value_range: [1.7, 3.0], unit: dimensionless, source: literature-median, note: "across 96 cities, GT 2.8 d"}
  - {name: R0, context: pandemic-1918, value_range: [1.3, 2.5], unit: dimensionless, source: literature-median, note: "GT approx 3 d; SYSTEMATICALLY LOWER than biggerstaff2014's 1.80 median for the same pandemic, because Boelle restricts to GT approx 3 d - a concrete demonstration of GT-assumption sensitivity"}
```

#### Zhuang et al. 2020, Int J Infect Dis — two countries, same method

```yaml
citation: zhuang2020ijid
authors: Zhuang Z, Zhao S, Lin Q, Cao P, Lou Y, Yang L, Yang S, He D, Xiao L
year: 2020
journal: International Journal of Infectious Diseases
doi: 10.1016/j.ijid.2020.04.044
pmid: "32334115"
pmc: PMC7194543
type: primary-modelling
verification: full-text
model: "stochastic branching process with negative-binomial offspring distribution; ML fitting under a Poisson observation likelihood, profile-likelihood CIs"
incidence_convention: n/a
setting: [South Korea, Italy]
period: "South Korea 2020-01-20 to 2020-03-01; Italy 2020-02-05 to 2020-03-05"
pathogen: SARS-CoV-2
time_unit: day
note: >
  CORRECTION FOUND IN VERIFICATION: an earlier version of this file recorded
  model: stochastic-SEIR and incidence_convention: beta*S*I/N. BOTH WERE FABRICATED.
  There is no compartmental model in this paper - no S/E/I/R states, no beta, no sigma, no gamma.
  The only fitted parameters are R0 itself and an unreported dispersion parameter k.
  This block was the only place in the file carrying a concrete incidence convention, which 2
  treats as the guard against a factor-of-N error. Nothing here supports it.
  The four R0 values differ ONLY by the assumed exponential-growth start date - the paper's own
  point, and the reason this entry is cited in 4.7.
locator: Methods paras 2-3 (model); The Study (R0 values)
params:
  - {name: R0, location: South-Korea, value: 2.6, ci: [2.3, 2.9], unit: dimensionless, source: fitted, assumption: "growth from 2020-01-31"}
  - {name: R0, location: South-Korea, value: 3.2, ci: [2.9, 3.5], unit: dimensionless, source: fitted, assumption: "growth from 2020-02-05"}
  - {name: R0, location: Italy,       value: 2.6, ci: [2.3, 2.9], unit: dimensionless, source: fitted, assumption: "growth from 2020-02-05"}
  - {name: R0, location: Italy,       value: 3.3, ci: [3.0, 3.6], unit: dimensionless, source: fitted, assumption: "growth from 2020-02-10"}
  - {name: serial_interval, distribution: gamma, mean: 4.5, sd: 3.1, unit: day, source: assumed, note: "assumed from prior literature; this is what converts growth rate into R0 and drives the start-date sensitivity"}
```

#### Marziano et al. 2023, Emerg Infect Dis — Sudan ebolavirus

```yaml
citation: marziano2023eid
authors: Marziano V, Guzzetta G, Longini I, Merler S
year: 2023
journal: Emerging Infectious Diseases
doi: 10.3201/eid2907.221718
pmid: "37347815"
pmc: PMC10310358
type: primary-modelling
verification: full-text
model: "renewal equation (Cori et al. formulation); serial interval used as a proxy for generation time"
incidence_convention: n/a
setting: Uganda
period: 2022-08 to 2022-11
pathogen: Sudan-ebolavirus
time_unit: day
note: >
  R0 was estimated from the MUBENDE DISTRICT epidemic curve only, not nationally - which matters
  given the paper's headline finding of marked between-district heterogeneity.
  The two R0 values are distinct estimates differing only by which serial interval was assumed;
  an earlier version of this file recorded their union [1.7, 3.5], which corresponds to neither.
  Stated upward-bias risks: superspreading events and rising case ascertainment.
locator: The Study paras 2 (SI), 4 (R0), 5 (district Rt); Figs 1D-F, 2B
params:
  - {name: serial_interval, outbreak: 2022, value: 11.7, ci: [8.2, 15.8], unit: day, source: fitted, n_pairs: 12, distribution: Weibull}
  - {name: serial_interval, outbreak: 2000-2001, value: 12.0, ci: [10.0, 14.2], unit: day, source: fitted, n_pairs: 24, distribution: Weibull, note: "larger sample than the 2022 estimate; independent confirmation"}
  - {name: R0, location: Mubende, value: 2.7, ci: [1.9, 3.5], unit: dimensionless, source: fitted, assumption: "2000-2001 serial interval"}
  - {name: R0, location: Mubende, value: 2.4, ci: [1.7, 3.3], unit: dimensionless, source: fitted, assumption: "2022 serial interval"}
  - {name: Rt, location: Kassanda, statistic: peak, value: 3.5, ci: [2.5, 4.9], unit: dimensionless, source: fitted}
  - {name: Rt, location: Mubende, statistic: trough, value: 0.71, ci: [0.50, 0.91], unit: dimensionless, source: fitted}
  - {name: R0, pathogen: Sudan-ebolavirus, scope: prior-literature, value_range: [1.3, 4.1], unit: dimensionless, source: assumed}
```

---

### 3.7 Serial interval and directly-estimated periods

#### Chan et al. 2024, medRxiv — influenza, with **direct** latent and infectious period estimates

The single most valuable entry for this project: it estimates the latent and infectious periods
directly rather than leaving them to be derived from generation times.

```yaml
citation: chan2024medrxiv
authors: Chan LYH, Morris SE, Stockwell MS, Bowman NM, Asturias E, Rao S, et al.
year: 2024
journal: medRxiv (preprint)
doi: 10.1101/2024.08.17.24312064
pmid: "39228738"
pmc: PMC11370535
type: primary-modelling
verification: full-text
peer_reviewed: false
setting: United States (7 sites)
period: 2021-2023
pathogen: influenza
n_subjects: 820
n_households: 246
time_unit: day
incidence_convention: n/a
model: "SEIR-structured Bayesian data augmentation imputing infection times"
note: >
  The latent / infectious / presymptomatic estimates are model-internal SEIR compartment durations
  and are STRONGLY conditional on the assumed incubation period - the paper reports only the two
  scenario extremes, not a primary point estimate, and warns they "should be interpreted with
  caution". Latent period may be biased SHORT by undocumented out-of-household exposure.
  Both seasons are post-COVID and atypical (H3N2-dominant, reduced population immunity, residual
  NPIs). n_subjects is the analysis sample; the abstract's "more than 200" counts index cases only.
locator: Results "The household data"; "Sensitivity of other transmission parameters to the incubation period"
params:
  - {name: generation_time_intrinsic, value: 3.2, ci: [2.9, 3.6], ci_type: credible, unit: day, source: fitted}
  - {name: generation_time_realized,  value: 2.8, ci: [2.7, 3.0], ci_type: credible, unit: day, source: fitted}
  - {name: serial_interval_intrinsic, value: 3.2, ci: [2.8, 3.5], sd: 2.2, sd_ci: [1.8, 2.6], ci_type: credible, unit: day, source: fitted}
  - {name: latent_period, scenario: short-incubation, value: 0.4, ci: [0.2, 0.6], ci_type: credible, unit: day, source: fitted, maps_to: sigma}
  - {name: latent_period, scenario: long-incubation,  value: 0.9, ci: [0.2, 1.6], ci_type: credible, unit: day, source: fitted, maps_to: sigma}
  - {name: infectious_period, stratum: symptomatic, scenario: short-incubation, value: 2.6, ci: [2.3, 3.0], ci_type: credible, unit: day, source: fitted, maps_to: gamma}
  - {name: infectious_period, stratum: symptomatic, scenario: long-incubation,  value: 1.2, ci: [0.7, 1.9], ci_type: credible, unit: day, source: fitted, maps_to: gamma}
  - {name: presymptomatic_infectious_period, scenario: short-incubation, value: 0.2, ci: [0.0, 0.4], ci_type: credible, unit: day, source: fitted, maps_to: kappa}
  - {name: presymptomatic_infectious_period, scenario: long-incubation,  value: 3.4, ci: [2.7, 4.1], ci_type: credible, unit: day, source: fitted, maps_to: kappa}
  - {name: presymptomatic_transmission_fraction, value_range: [0.03, 0.76], ci_low: [0.0, 0.06], ci_high: [0.65, 0.87], unit: fraction, source: fitted}
  - {name: incubation_period, distribution: gamma, mean: 1.55, sd: 0.66, unit: day, source: assumed, via: lessler2009lancetid}
  - {name: relative_infectiousness_asymptomatic, value: 0.57, sensitivity_range: [0.11, 1.54], unit: ratio, source: assumed, maps_to: beta_A/beta_I, note: "an ASSUMPTION in this paper, but an independent modelling choice for the same quantity"}
```

#### Levy et al. 2013, Am J Epidemiol — Bangkok households

```yaml
citation: levy2013aje
authors: Levy JW, Cowling BJ, Simmerman JM, Olsen SJ, Fang VJ, Suntarattiwong P, et al.
year: 2013
journal: American Journal of Epidemiology
doi: 10.1093/aje/kws402
pmid: "23629874"
pmc: PMC3676150
type: primary-empirical
verification: abstract-only
design: "randomised non-pharmaceutical-intervention household trial (hand hygiene / face mask arms)"
setting: Bangkok, Thailand
period: 2008-2011
pathogen: influenza
n_index_cases: 251
n_infected_contacts: 315
time_unit: day
incidence_convention: n/a
note: >
  PMC holds no full-text body (AJE author manuscript). Abstract-verified only.
  ALL 251 index cases are PEDIATRIC, and the study is a randomised NPI trial - both push the
  serial interval away from a general-population value. The abstract itself reports that SI varied
  by index-case age, contact age and proximity time, so 3.3 d is a population-specific average.
locator: Abstract only
params:
  - {name: serial_interval, subtype: all,         value: 3.3, unit: day, source: fitted, caveat: pediatric-index-cases}
  - {name: serial_interval, subtype: A-H1N1pdm09, value: 3.1, unit: day, source: fitted}
  - {name: serial_interval, subtype: B,           value: 3.7, unit: day, source: fitted, note: "22% longer than pdm09, 95% CI [4%, 43%] - the CI is on the percentage difference, not the SI"}
```

#### Petrie et al. 2013, PLoS One — Michigan households

```yaml
citation: petrie2013plosone
authors: Petrie JG, Ohmit SE, Cowling BJ, Johnson E, Cross RT, Malosh RE, Thompson MG, Monto AS
year: 2013
journal: PLoS One
doi: 10.1371/journal.pone.0075339
pmid: "24086511"
pmc: PMC3783407
type: primary-empirical
verification: full-text
design: "prospective household cohort (HIVE), enrolled pre-season"
setting: Michigan, United States
period: 2010-2011
pathogen: influenza
n_households: 328
n_participants: 1441
time_unit: day
incidence_convention: n/a
note: >
  Selection bias: households required >=4 members including >=2 children; 59% of index cases were
  children under 9. Only symptomatic members were tested, so the SIR is an underestimate.
  Illness duration must NOT be read as an infectious period - the authors: "the infectious period
  has also been estimated to be days shorter than the duration of symptoms", and illness was
  unresolved for 52% of cases at final follow-up.
locator: Table 4 (serial intervals); Table 3 (SIR); Results
params:
  - {name: serial_interval, subtype: all,         value: 3.2, ci: [2.4, 3.9], unit: day, source: fitted, n_secondary: 30, method: "bootstrap, 1000 resamples"}
  - {name: serial_interval, subtype: A-H3N2,      value: 2.5, ci: [1.8, 3.3], unit: day, source: fitted, n_secondary: 17}
  - {name: serial_interval, subtype: A-pH1N1,     value: 2.8, ci: [1.3, 5.0], unit: day, source: fitted, n_secondary: 5}
  - {name: serial_interval, subtype: B,           value: 4.9, ci: [3.3, 6.3], unit: day, source: fitted, n_secondary: 8, note: "p=.02 vs influenza A"}
  - {name: secondary_infection_risk, value: 0.097, unit: fraction, source: fitted, n_exposed: 267, caveat: underestimate-symptomatic-testing-only}
  - {name: illness_duration, value: 8, unit: day, source: fitted, caveat: "NOT an infectious period; right-censored, 52% unresolved"}
```

#### Rai et al. 2020, Clin Epidemiol Glob Health — SARS-CoV-2 serial interval

```yaml
citation: rai2020cegh
authors: Rai B, Shukla A, Dwivedi LK
year: 2020
journal: Clinical Epidemiology and Global Health
doi: 10.1016/j.cegh.2020.08.007
pmid: "32869006"
pmc: PMC7448781
type: meta-analysis
verification: full-text
n_studies: 11
n_estimates: 12
n_pairs: 1794
setting: global
pathogen: SARS-CoV-2
period: 2020-01-14 to 2020-03-02
time_unit: day
incidence_convention: n/a
heterogeneity: {I2: 89.9, tau2: 1.4834}
preferred_model: random-effects
note: >
  This is a SARS-CoV-2 source. An earlier version of this file filed it under an
  "Influenza serial interval" heading, which was simply wrong.
  The authors recommend the random-effects value: "The pooled estimate from random effect model is
  more appropriate due to the presence of considerable heterogeneity."
  Strong temporal trend within the window: "Initial studies provided a higher estimate of serial
  interval of around 6 to 7, which significantly reduced to 4 to 5 in the later studies" - so the
  pooled value sits between two regimes. Egger's and Begg's tests show no small-study bias.
locator: Abstract + Results summary-statistics table, forest plot
params:
  - {name: serial_interval, value: 5.19, ci: [4.37, 6.02], unit: day, source: pooled, model: random-effects, preferred: true}
  - {name: serial_interval, value: 5.40, ci: [5.19, 5.61], unit: day, source: pooled, model: fixed-effects, caveat: "CI spuriously narrow at I2=89.9%"}
  - {name: serial_interval, pathogen: influenza,  value: 3.6, ci: [2.9, 4.3], unit: day, source: assumed, note: "comparator cited in Discussion"}
  - {name: serial_interval, pathogen: MERS-CoV,   value: 7.6, ci: [2.5, 23.1], unit: day, source: assumed, note: "comparator cited in Discussion"}
  - {name: serial_interval, pathogen: SARS-CoV,   value: 8.4, sd: 3.8, unit: day, source: assumed, note: "comparator cited in Discussion"}
  - {name: serial_interval, pathogen: measles,    value: 11.7, unit: day, source: assumed, note: "comparator cited in Discussion"}
```

---

## 4. Part 2 — Parameter decisions

These blocks are **hand-written**, and they are the only thing the config should read. Each states a
chosen range and the reasoning that produced it from Part 1. Nothing else in this file duplicates
these numbers.

Per §1, two ranges are given where they differ meaningfully: a `covid_like` envelope for
respiratory-pandemic forecasting, and a `broad` envelope covering every pathogen in Part 1.
Where evidence is ambiguous these ranges **widen rather than choose** — the cost of a too-wide init
range is restarts, the cost of a too-narrow one is the basin.

### 4.1 `sigma` — latent progression E → I (or E → P)

```yaml
parameter: sigma
appears_in: [seir, seirs, seis, seiar, sepiar]
meaning: rate of progression out of the exposed compartment
unit: 1/day
init_dist: loguniform
range_covid_like: [0.17, 0.45]
range_broad: [0.08, 2.5]
hard_bounds: [0.02, 5.0]
rationale: >
  sigma = 1/latent, NOT 1/incubation. The correct statistic is the START of infectiousness relative
  to symptom onset, which byrne2020bmjopen reports via He et al. as 2.3 d BEFORE onset
  (95% CI 0.8-3.0). With incubation pooling at 5.7-6.6 d (rai2021jpublichealth,
  wu2022jamanetworkopen, alene2021bmcid, xu2023bmcmed ancestral 6.50), latent is roughly
  6.5 - 2.3 = 4.2 d, and propagating the CI 0.8-3.0 gives latent 3.5-5.7 d -> sigma 0.18-0.29.
  Widened to 0.17-0.45 to cover Omicron's shorter incubation (3.42-3.49 d) and Ma et al.'s
  upper-limit latent period of 2.52 d.
  The broad range runs from measles (lessler2009lancetid 12.5 d -> 0.08) to influenza, where
  chan2024medrxiv DIRECTLY estimates a latent period of 0.4-0.9 d -> sigma 1.1-2.5 /day. That
  direct measurement replaces the previous reliance on lessler2009's influenza-B incubation of
  0.6 d, which the same paper flags as likely biased low (both source studies define onset as
  first fever).
correction_history: >
  An earlier version anchored this range on caseybryars2021bmjopen's "-2.6 days before onset".
  Full-text verification found that (a) -2.6 is ONE of 18 estimates - the extreme, from Vietnam -
  against an across-estimate mean of -0.67 d and median of -0.70 d, and (b) mean transmission time
  is the centre of mass of the generation-time distribution, not the start of infectiousness, with
  per-estimate SDs of 3.5-8.8 d. The paper never estimates a latent period at all. Both the
  magnitude and the statistic were wrong; the citation has moved to byrne2020bmjopen/He et al.
  caseybryars2021bmjopen has since been removed from the evidence table altogether (see §6).
sources: [byrne2020bmjopen, chan2024medrxiv, lessler2009lancetid, wu2022jamanetworkopen, xu2023bmcmed, rai2021jpublichealth, alene2021bmcid]
```

### 4.2 `gamma` — recovery I → R

```yaml
parameter: gamma
appears_in: [sis, sir, sirs, seir, seirs, seis, siar, seiar, sepiar]
meaning: recovery / removal rate from the symptomatic infectious compartment
unit: 1/day
init_dist: loguniform
range_covid_like: [0.10, 0.25]
range_broad: [0.07, 0.85]
hard_bounds: [0.02, 2.0]
rationale: >
  For SARS-CoV-2, two independent anchors agree on 4-10 days:
  cevik2021lancetmicrobe's culture data (no viable virus beyond day 9) with the authors' own
  operational recommendation of 10 days for non-severe cases; and byrne2020bmjopen via He et al.,
  a total symptomatic infectious period of 9.3 d (95% CI 7.8-10.0) composed of 2.3 d pre-onset plus
  7 d post-onset. Ma et al. in the same review gives a 5 d median. That spans gamma 0.10-0.25.
  The 17-day RNA-shedding figure must NOT be used; it would give gamma ~0.06 and roughly halve the
  implied R0. Wolfel's culture data (viable virus day 3-8) independently corroborates the ceiling.
  The broad upper end now rests on a DIRECT measurement rather than a derivation:
  chan2024medrxiv estimates an influenza symptomatic infectious period of 1.2-2.6 d -> 0.38-0.83.
  Lower end from Ebola (serial interval 11.7-12.0 d, marziano2023eid).
correction_history: >
  An earlier version recorded byrne2020bmjopen's asymptomatic infectious period as 6.5-9.5 d,
  taken from that paper's abstract. The paper's own Conclusion says 4-9.5 d and the figure 6.5
  appears nowhere in the body; the underlying strata are 9.5 d (asymptomatic at diagnosis),
  6.0 d (never symptomatic) and 4.0 d (asymptomatic, normal CT). The abstract is inconsistent with
  the paper. This is the clearest single case for full-text verification in the file.
sources: [cevik2021lancetmicrobe, byrne2020bmjopen, chan2024medrxiv, marziano2023eid, petrie2013plosone]
```

### 4.3 `gamma_A` — recovery A → R, via ratio

```yaml
parameter: gamma_A
appears_in: [siar, seiar, sepiar]
meaning: recovery rate from the asymptomatic compartment
unit: 1/day
init_dist: derived
formula: gamma_A = gamma * ratio
ratio_dist: uniform
ratio_range: [0.8, 1.8]
hard_bounds: [0.02, 2.0]
rationale: >
  Sample the RATIO, not the level. Independent draws for gamma_I and gamma_A create configurations
  where the two compartments are interchangeable, which combined with a free prob_sym produces
  near-exact label degeneracy between I and A - the optimiser then wanders a flat valley.
  Direct evidence now exists and points to FASTER asymptomatic clearance, so the ratio sits above 1:
  cevik2021lancetmicrobe found faster viral clearance in asymptomatic individuals in 5 of 6 studies
  despite similar initial viral loads, and notes the same pattern in influenza and MERS-CoV.
  Quantitatively, byrne2020bmjopen gives asymptomatic 4.0-9.5 d (Hu) and 7.25 d (Ma) against a
  symptomatic 5-9.3 d, i.e. broadly comparable with a tilt toward faster clearance.
confidence: medium
correction_history: >
  An earlier version was marked confidence: low with the note "direct evidence is thin". Full-text
  verification of cevik2021lancetmicrobe found the 5-of-6-studies result, which was present in the
  paper but not in the abstract. Upper end of the ratio widened from 1.6 to 1.8 accordingly.
sources: [cevik2021lancetmicrobe, byrne2020bmjopen]
```

### 4.4 `kappa` — presymptomatic progression P → I/A

```yaml
parameter: kappa
appears_in: [sepiar]
meaning: rate of leaving the presymptomatic infectious compartment
unit: 1/day
init_dist: loguniform
range_covid_like: [0.25, 1.0]
range_broad: [0.20, 5.0]
hard_bounds: [0.05, 10.0]
rationale: >
  byrne2020bmjopen gives a presymptomatic infectious period of <1 to 4 days with the paper's own
  central tendency "cautiously approximating to 2 days, on average" -> kappa ~0.5 /day, and notes
  that current models use 0.5-2.4 d. That sets the covid_like range at 0.25-1.0.
  Consistent with byrne2020bmjopen via He et al., where presymptomatic transmission is 44%
  (95% CI 25-69%) of the total.
  The broad upper end comes from chan2024medrxiv's direct influenza estimate of 0.2-3.4 d, whose
  lower scenario implies kappa up to 5 /day. That parameter is highly incubation-sensitive in the
  source, so the range is deliberately wide.
sources: [byrne2020bmjopen, chan2024medrxiv]
correction_history: >
  An earlier version recorded only the endpoints "<1 to 4 days" and set range_broad to [0.20, 1.5].
  Full-text verification surfaced byrne2020bmjopen's own central tendency of ~2 days, and
  chan2024medrxiv's direct influenza estimate of 0.2-3.4 d, whose lower scenario implies kappa up
  to 5 /day. The broad ceiling was raised accordingly.
  caseybryars2021bmjopen (presymptomatic share 45.9-69.1%) was removed after human verification
  and replaced by He et al.'s 44% (25-69%); it was corroboration only, so no range moved.
known_issue: >
  kappa is absent from PriorSepiar.kinetic_parameters and from its kinetic tuple
  (src/priors/sepiar.py), so it cannot be corrected by a parameter-level UDE and is not logged.
  There is also no configs/priors/sepiar.yaml. Both need fixing before this range is usable.
```

### 4.5 `omega` — waning immunity R → S

```yaml
parameter: omega
appears_in: [sirs, seirs]
meaning: rate of return from recovered to susceptible
unit: 1/day
init_dist: loguniform
range_covid_like: [3.0e-4, 4.0e-3]
range_broad: [1.0e-5, 1.0e-2]
hard_bounds: [1.0e-6, 5.0e-2]
rationale: >
  covid19forecasting2023lancet reports protection against REINFECTION (not against severe disease,
  which stays high and would give a spuriously tiny omega) at several time points. Fitting
  exponential decay gives a range that depends heavily on which points are used:
    pre-Omicron 4wk anchor              -> 5.7e-3 /day
    pre-Omicron 40wk anchor             -> 8.6e-4 /day
    pre-Omicron 80wk anchor             -> 1.05e-3 /day
    pre-Omicron 4->40wk two-point       -> 3.2e-4 /day
    pre-Omicron 40->80wk two-point      -> 1.24e-3 /day
    pre-Omicron 3-point, free intercept -> 8.1e-4 /day with P(0) = 0.91
    Omicron BA.1 40wk anchor            -> 3.6e-3 /day
    Omicron BA.2 4->40wk two-point      -> 3.3e-3 /day
  The range spans this whole derived set rather than choosing one reading, because for an INIT range a
  wrong choice costs the basin while extra width only costs restarts. The Omicron end is well
  determined - the BA.2 pair independently reproduces the BA.1 value to within 10%.
  The broad range extends down to measles, where dynamice2025pgph assumes lifelong immunity
  (omega = 0), approximated here by the lower bound.
  Log-uniform is essential: this parameter spans two to three decades and is three orders of
  magnitude smaller than every other rate in the model.
sources: [covid19forecasting2023lancet, dynamice2025pgph]
correction_history: >
  An earlier version used range_covid_like [7.0e-4, 4.0e-3], derived from a SINGLE anchor at
  40 weeks. Full-text verification found two further pre-Omicron time points (4 weeks 85.2%,
  80 weeks 55.5%) and an independent BA.2 pair, which together put the lower bound near 3.0e-4 -
  roughly 2x below what was recorded. The 45.3% BA.1 figure was also mislabelled `at_weeks: 0`;
  it is a pooled all-times estimate and the paper gives no week-zero value for any variant.
caveat: >
  TWO assumptions here are this file's and NOT the source's, and both were confirmed unsupported
  during full-text verification:
  (1) EXPONENTIAL SHAPE. The paper fits a monotone non-increasing spline in logit space with 6-8
      internal knots. It reports no decay rate, no half-life, no parametric waning function, and
      never uses the word exponential. Its fitted curve (85.2 -> 78.6 -> 55.5) is nearly flat then
      steepening, i.e. slower-than-exponential early and faster-than-exponential late.
  (2) ALL-OR-NOTHING IMMUNITY. The paper pools hazard ratios, incidence rate ratios, relative risks
      and odds ratios. A relative reduction in infection HAZARD is the canonical LEAKY quantity -
      it says the previously-infected experience ~21% of the force of infection at 40 weeks, not
      that 78.6% are sterilely immune. An SIRS R->S transition is structurally all-or-nothing, so
      the model cannot represent the measured quantity faithfully.
  Also note initial protection is ~85-91%, not 100%. Anchoring exp(-omega*t) = P(t) at a single t
  silently charges the missing 10-15% to waning, which is why the 4-week anchor blows up to
  5.7e-3 and the 4->40-week slope collapses to 3.2e-4.
```

### 4.6 `prob_sym` — symptomatic fraction

```yaml
parameter: prob_sym
appears_in: [siar, seiar, sepiar]
meaning: fraction of infections that become symptomatic
unit: fraction
init_dist: uniform
range_covid_like: [0.65, 0.92]
range_broad: [0.30, 0.98]
hard_bounds: [0.05, 0.99]
rationale: >
  Centred on the only DIRECTLY STATED value in the literature surveyed:
  buitragogarcia2020plosmed performs the subtraction itself and reports a symptomatic fraction of
  80% (95% CI 75-83%). Corroborated by the sources with a valid "throughout follow-up" numerator:
  buitragogarcia2022plosmed contact-tracing 19% asymptomatic (-> 81% symptomatic),
  the Diamond Princess right-censoring-adjusted estimate of 17.9% asymptomatic (-> 82%),
  and yaneslane2020plosone's nursing-home through-follow-up 27.9% (-> 72%).
  Range 0.65-0.92 keeps the previous width while re-centring on ~0.80.
  The broad range respects buitragogarcia2022plosmed's prediction interval of 2-90% asymptomatic
  rather than its point estimates, per Provenance point 2.
  Uniform, not log-uniform - this is a bounded proportion, not a rate.
correction_history: >
  An earlier version used [0.55, 0.85], centred ~0.10 too low, because it averaged in sources whose
  numerator is "asymptomatic AT TESTING" rather than "throughout follow-up". It also missed the
  directly stated 80% figure entirely, deriving its own value from asymptomatic fractions instead.
design_note: >
  THE TRAP IS THE NUMERATOR, NOT THE DENOMINATOR. An earlier version of this note blamed differing
  denominators for the spread across sources. Full-text verification found that five of the seven
  sources share essentially one denominator (test-positive / confirmed persons), and that the two
  endpoints of the apparent 15.6%-46% range - he2021jmedvirol and ma2021jamanetworkopen - have
  IDENTICAL denominators AND identical numerator rules. Their gap is study mix, era and publication
  bias, which ma2021 says itself.
  What actually drives the spread, in order:
  (1) Asymptomatic AT TESTING vs THROUGHOUT FOLLOW-UP, worth a factor of 1.6-2.2 and measurable
      within the same patients: yaneslane2020plosone nursing-home 53.6% -> 27.9%, obstetric
      95.1% -> 58.8%, Vo' Italy 53.4% -> 39.7%; he2021jmedvirol's own 48.9% presymptomatic share
      implies the same correction. ma2021, he2021, shang2022 and yu2022 ALL use the at-testing
      numerator and all overstate.
  (2) Ascertainment and design, a factor of 2-3: buitragogarcia2022plosmed gives contact
      investigations 16% vs institutional screening 45%, and information-bias risk alone moved
      screening estimates from 29% to 47%.
  (3) Genuine population difference - real but the smallest slice. Age is the solid signal
      (hospitalised children 27% vs adults 11%).
  The variant signal is WEAKER than an earlier version claimed: yu2022jmedvirol's Omicron-vs-Delta
  gap is two separately pooled analyses over disjoint study sets and calendar windows, not a
  within-study contrast, so era, vaccination coverage and testing policy are fully confounded with
  variant. It has been demoted from this rationale.
sources: [buitragogarcia2020plosmed, buitragogarcia2022plosmed, ma2021jamanetworkopen, he2021jmedvirol, shang2022vaccines, yaneslane2020plosone]
```

### 4.7 `beta`, `beta_I` — R₀ × `gamma`

```yaml
parameter: beta
appears_in: all
meaning: transmission rate
unit: 1/day
init_dist: loguniform
range_covid_like: [0.15, 1.5]
range_broad: [0.03, 15.0]
hard_bounds: [0.005, 50.0]
construction: beta = R0 * gamma   (SIR: R0 = beta / gamma), plausible R0 x plausible gamma
possible_refinement:
  # not implemented: a per-dataset start from the observed early growth rate r
  method: early-exponential-growth
  formula:
    sir_sis:  beta = r + gamma
    seir:     beta = (r + sigma) * (r + gamma) / sigma
  where: r = early exponential growth rate, from regressing log(incidence) on t over the first points
rationale: >
  beta is contact rate x transmissibility x intervention regime, not a disease constant, and it is
  the parameter that genuinely differs across the deployments this framework targets. Four of the
  retrieved sources argue against transferring it from the literature at all:
  - dhungel2022ijerph: "We recommend that the basic reproduction number not be used as policy tools
    or to inform the public about the current state of pandemics... they should be deprecated"
    (81 studies, estimates 0.4-12.58, plus an R0 of 14.8 outside the meta-analysed set).
  - guerra2017lancetid and dynamice2025pgph both recommend locally-derived values over transfer.
  - zhuang2020ijid shows R0 moving from 2.6 to 3.3 within one study purely from the assumed
    growth-start date.
  - boelle2011influenza shows the assumed generation time alone moving R0 from 3.1 to 2.2,
    3.4 to 1.9, and 2.0 to 1.4.
  So no single literature beta is transferred. Instead the init range is plausible R0 x plausible
  gamma, made wide enough to cover the whole deployment envelope, and the optimiser fits beta to
  the data from a start inside it. Per §1, a too-wide range costs restarts; a too-narrow one costs
  the basin.
  NOTE: no source in this file states its incidence convention, so the literature cannot even
  resolve frequency- vs density-dependence for us. Building beta from the dimensionless R0 avoids
  the problem: R0 x gamma is a beta in our frequency-dependent convention (beta*S*I/N).
range_rationale: >
  Lower end: zoonotic/novel influenza R0 median 0.34 (biggerstaff2014bmcid) and seasonal 1.28,
  times gamma 0.10 -> ~0.03.
  Upper end raised substantially: dynamice2025pgph fits measles R0 up to 147 (95% CrI 76.5-208)
  across 172 serosurveys, with only 12.8% of estimates in the textbook 12-18 band and 75% below 12.
  At gamma ~0.10 that implies beta up to ~15.
  For COVID-like deployments, R0 1.82 (dhungel2022ijerph bias-corrected) to ~6.5
  (alimohamadi2020jpmph upper study range) times gamma 0.10-0.25 -> roughly 0.15-1.5.
correction_history: >
  An earlier version treated these ranges as a fallback for a per-dataset derivation from the
  early growth rate r; they are now the init ranges, and the derivation is a possible refinement.
  An earlier version set range_broad (then fallback_range_broad) to [0.10, 3.0] on the reasoning
  that it "extends to measles-like R0", treating that as ~18. dynamice2025pgph puts the measles ceiling at 147, so the
  upper bound was nearly an order of magnitude too low.
sources: [dhungel2022ijerph, alimohamadi2020jpmph, biggerstaff2014bmcid, guerra2017lancetid, dynamice2025pgph, boelle2011influenza, zhuang2020ijid, marziano2023eid]
```

### 4.8 `beta_A` / `beta_P` — as ratios to `beta_I`

```yaml
parameter: beta_A
appears_in: [siar, seiar, sepiar]
meaning: transmission rate of asymptomatic infectives
unit: 1/day
init_dist: derived
formula: beta_A = beta_I * ratio
ratio_dist: loguniform
ratio_range: [0.11, 0.95]
hard_bounds: [0.001, 10.0]
rationale: >
  buitragogarcia2022plosmed gives a relative secondary attack rate for asymptomatic vs symptomatic
  index cases of 0.32 (95% CI 0.16-0.64), pooled over 7 studies that each made the comparison
  WITHIN the same study population - the best available design, and the authors say so.
  The range is set from the PREDICTION INTERVAL 0.11-0.95, not the CI. Corroborated independently
  by chan2024medrxiv, which assumes 0.57 (sensitivity range 0.11-1.54) for the same quantity, and
  by buitragogarcia2020plosmed's earlier 0.35 (0.10-1.27).
  Sampling as a ratio rather than independently is what prevents I/A label degeneracy.
correction_history: >
  An earlier version used [0.2, 0.7], justified as bracketing "both point estimates and most of the
  CI" - which is precisely the error this file's own Provenance point 2 warns against. The CI
  describes uncertainty in the mean; the prediction interval describes where a new observation
  falls. Also corrected: n_studies is 7, not 8 - the eighth study compared asymptomatic with
  PRESYMPTOMATIC index cases.
caveat: >
  This is a CUMULATIVE ATTACK-RATE ratio, not an instantaneous transmission-rate ratio. SAR
  integrates transmissibility over the whole infectious period, so mapping it to beta_A/beta_I is
  only exact if the asymptomatic and symptomatic infectious periods are equal - and 4.3 says they
  are not. Part of the 0.32 may already be counted in gamma_A; watch for double-discounting.
  Three stated biases push the ratio TOWARD 1, so the true biological value is plausibly lower:
  symptomatic index cases isolate and reduce contacts (depressing the denominator); some
  "asymptomatic" index cases were presymptomatic, and presymptomatic transmission is NOT reduced;
  and no clustering adjustment was made, so the CI is anti-conservative.
sources: [buitragogarcia2022plosmed, buitragogarcia2020plosmed, chan2024medrxiv]
```

```yaml
parameter: beta_P
appears_in: [sepiar]
meaning: transmission rate of presymptomatic infectives
unit: 1/day
init_dist: derived
formula: beta_P = beta_I * ratio
ratio_dist: uniform
ratio_range: [0.5, 2.0]
hard_bounds: [0.001, 10.0]
rationale: >
  Now backed by a direct measurement rather than inference. buitragogarcia2022plosmed reports a
  presymptomatic vs symptomatic relative secondary attack rate of 1.00 (95% CI 0.37-2.71,
  prediction interval 0.11-9.12, 4 studies) - presymptomatic index cases transmit at essentially
  the same per-contact rate as symptomatic ones. The 2020 version gave 0.63 (0.18-2.26).
  Centred on 1.0 accordingly, with the range widened from the CI toward the prediction interval
  without going to the full 0.11-9.12, which is dominated by 4 small studies.
  Consistent with the mechanism: byrne2020bmjopen puts presymptomatic transmission at 44%
  (95% CI 25-69%) of the total (via He et al.) despite the P compartment lasting only <1-4 d, which
  requires per-capita infectiousness at least comparable to symptomatic. cevik2021lancetmicrobe
  puts peak viral load in the first week, around symptom onset.
correction_history: >
  An earlier version used [0.8, 1.5] and cited no direct evidence for the ratio. The RR 1.00 figure
  was present in buitragogarcia2022plosmed but not recorded.
confidence: medium
sources: [buitragogarcia2022plosmed, buitragogarcia2020plosmed, byrne2020bmjopen, cevik2021lancetmicrobe]
```

---

## 5. Summary table

Initialisation ranges only. Hard bounds are deliberately wider — they are numerical guardrails, not
statements of belief, and should never bind during a normal fit.

| Parameter    | Dist               | COVID-like init | Broad init    | Hard bounds   | Basis                                        |
| ------------ | ------------------ | --------------- | ------------- | ------------- | -------------------------------------------- |
| `sigma`    | log-uniform        | 0.17 – 0.45    | 0.08 – 2.5   | 0.02 – 5.0   | infectiousness starts 2.3 d pre-onset        |
| `gamma`    | log-uniform        | 0.10 – 0.25    | 0.07 – 0.85  | 0.02 – 2.0   | culturable virus ≤ 9 d; direct influenza IP |
| `gamma_A`  | ratio ×`gamma`  | 0.8 – 1.8      | 0.8 – 1.8    | 0.02 – 2.0   | faster clearance in 5 of 6 studies           |
| `kappa`    | log-uniform        | 0.25 – 1.0     | 0.20 – 5.0   | 0.05 – 10.0  | presymptomatic ≈ 2 d mean                   |
| `omega`    | log-uniform        | 3e-4 – 4e-3    | 1e-5 – 1e-2  | 1e-6 – 5e-2  | protection at 4/40/80 weeks                  |
| `prob_sym` | uniform            | 0.65 – 0.92    | 0.30 – 0.98  | 0.05 – 0.99  | stated 80% (75–83%)                         |
| `beta`     | log-uniform        | 0.15 – 1.5     | 0.03 – 15.0  | 0.005 – 50.0 | R₀ × `gamma` (§4.7)                          |
| `beta_A`   | ratio ×`beta_I` | 0.11 – 0.95    | 0.11 – 0.95  | 0.001 – 10.0 | relative SAR 0.32,**PI**               |
| `beta_P`   | ratio ×`beta_I` | 0.5 – 2.0      | 0.5 – 2.0    | 0.001 – 10.0 | relative SAR 1.00                            |

Coverage check: `sigma` broad spans 1.5 decades, `gamma` 1.1, `kappa` 1.4, `omega` 3.0,
`beta` 2.7. `omega` is the widest and therefore the binding constraint: with 10
log-uniform restarts, consecutive draws sit ~0.3 decades apart. If that resolution proves too
coarse, **add restarts rather than narrowing the range** — the ranges are wide because the
evidence is genuinely ambiguous, not because they are unconsidered.

---

## 6. Excluded, not found, and unverifiable

| Item                                                 | Why                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sigma` for SEIS specifically                      | No source separates the SEIS latent period from SEIR; same value used.                                                                                                                                                                                                                                                                                                                                                                 |
| `sigma_quad` (`src/priors/sir_quad.py`)          | Quadratic-incidence coefficient, not a biological rate. No literature value exists, and unlike every other parameter here it is**not** scale-invariant — it carries a factor of `y_scale`. Synthetic-generator knob only.                                                                                                                                                                                                     |
| Benvari 2022 (`10.1007/s12519-022-00553-1`)        | Gastrointestinal RNA shedding in children. Not infectiousness.                                                                                                                                                                                                                                                                                                                                                                         |
| Prakoso 2021 (`10.14202/vetworld.2021.2782-2792`)  | SARS-CoV-2 in domesticated animals. Out of scope.                                                                                                                                                                                                                                                                                                                                                                                      |
| Flacco 2022 (`10.3389/fmed.2022.1023507`)          | Vaccine-conferred reinfection protection as odds ratios; not convertible to a natural-immunity waning rate.                                                                                                                                                                                                                                                                                                                            |
| Nka 2022 (`10.1371/journal.pone.0272839`)          | Protocol only, no results.                                                                                                                                                                                                                                                                                                                                                                                                             |
| Shi 2024 (`10.1111/irv.13348`)                     | Omicron household asymptomatic proportion — only 3 eligible studies, authors declined to pool.                                                                                                                                                                                                                                                                                                                                        |
| Direct fitted`beta` values                         | Deliberately not collected;`beta` is built as R₀ × `gamma` (§4.7).                                                                                                                                                                                                                                                                                                                                                                    |
| Pertussis, mumps R₀                                 | Searched, no high-quality systematic review retrieved. Outside the respiratory-viral envelope anyway.                                                                                                                                                                                                                                                                                                                                  |
| Casey-Bryars 2021 (`10.1136/bmjopen-2020-041240`)  | Removed after human verification. Its reported quantity (mean transmission time relative to onset, the centre of mass of the generation-time distribution) maps to no kinetic parameter here, it never estimates a latent period, and its across-estimate summaries could not be matched to the paper. Its only remaining use, corroborating the presymptomatic share of transmission, is covered by`byrne2020bmjopen` via He et al. |
| Influenza infectious period from a systematic review | None retrieved, but no longer needed —`chan2024medrxiv` estimates it directly.                                                                                                                                                                                                                                                                                                                                                      |

### Sources that could not be verified against full text

Five of 29. None is load-bearing for any Part 2 decision; all are retained as corroboration.

| Citation               | Reason                                    | Consequence                                                                                                                        |
| ---------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `he2020jmedvirol`    | PMC record has an empty full-text body    | Pooling model, sensitivity method and heterogeneity all unknown. Narrow R₀ CI deserves scepticism.                                |
| `he2021jmedvirol`    | PMC record has an empty full-text body    | Denominator and numerator inferred from abstract wording.                                                                          |
| `yu2022jmedvirol`    | PMC record has an empty full-text body    | The "within-study contrast" error was caught from the abstract's Methods sentence, but nothing else could be checked.              |
| `levy2013aje`        | AJE author manuscript, no XML body in PMC | Subtype-specific values in the body are unavailable.                                                                               |
| `guerra2017lancetid` | No PMC ID; Lancet paywall                 | Stratified medians unavailable. Partially worked around via`dynamice2025pgph`, which quotes Guerra's 1.43–770 range secondhand. |

---

## 7. Maintenance

**Adding a source.** Add a section under the relevant Part 1 subsection with a self-contained
`yaml` block. Mandatory fields: `citation`, `doi`, `verification`, `time_unit`,
`incidence_convention`, and `source` on every param. Then revisit the affected Part 2 decision
block — Part 2 is not auto-derived, and a new source that does not shift a decision should still be
recorded as having been considered.

**Verify against full text, not abstracts.** The first version of this file was built entirely from
PubMed abstracts. Full-text verification of 24 of the 29 sources found: one fabricated field
(`zhuang2020ijid`'s model and incidence convention), one wrong setting (`alimohamadi2020jpmph`
recorded as global when every study was Chinese), one abstract/body contradiction
(`byrne2020bmjopen`'s 6.5 vs 4.0 days), one derivation built on an outlier and the wrong statistic
(`sigma` from `caseybryars2021bmjopen`), one misfiled block, three single-study values mislabelled
`pooled`, and several missing heterogeneity statistics. **Every Part 2 range moved.** Treat
abstract-only extraction as a draft, never a result.

**Human verification.** `docs/literature/VERIFICATION_CHECKLIST.md` is generated from this file by
`scripts/build_verification_checklist.py`. It lists every observation paper-by-paper with two tick
boxes — `T` (transcribed correctly) and `I` (interpreted correctly) — because those fail
independently and `I` is where the real errors have been. Rows are auto-prioritised: **P1** means
the value is quoted in a Part 2 rationale and therefore actually sets a range. Start there; the
other tiers are corroboration. Ticks are preserved across regeneration, keyed on the observation's
value — so correcting a number invalidates its tick rather than carrying it over.

**Verification record (2026-10-05).** The `T` pass is done: 201 of 215 observations ticked by hand.
The remaining 14 could not be found by hand and were then located in the full text by search
(several are typeset with a middle dot, `5·6`, which defeats a plain-text search); their passages
are recorded in the observations' notes and caveats, but they carry no human tick. The `I` pass was
**deliberately not performed**. Treat every interpretation in Part 1 (right quantity, denominator,
interval type, population) as the extractor's reading, not a checked one.

**Regenerating a cross-source view.** Every numeric record lives in a fenced `yaml` block with its
citation key inside, so a parser can glob all blocks in this file and emit a parameter-major table
without tracking Markdown structure. Part 2 blocks are distinguished by having a `parameter:` key
at top level rather than `citation:`.

**Wiring to config.** Only the Part 2 blocks should be read by config generation. If a number
appears in both Part 1 and a config, that is a bug — Part 1 is evidence, Part 2 is decision.

**Open dependency — still unresolved.** The unit convention in §2 rests on the reading that kinetic
parameters are per-day. `src/utils/printing_reporting.py:232` prints `value / t_scale` under the
header "Physical (/day)", implying the opposite. One of the two is wrong. Confirm empirically —
generate synthetic data from a known `beta` via `scripts/gen_synth_from_prior.py` and check the
doubling time — **before these ranges are wired into any config**. If the reporting code turns out
to be right, every rate in this file needs rescaling by `t_scale`.
