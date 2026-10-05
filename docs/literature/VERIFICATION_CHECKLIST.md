# Verification checklist

**Generated file — do not edit anything but the tick boxes.**
Regenerate with `uv run python scripts/build_verification_checklist.py`;
your ticks are preserved across regeneration.

Two independent checks per row, because they fail differently:

- **T — transcribed**: does the number (and its interval) match the paper?
- **I — interpreted**: does it *mean* what the file claims? Right quantity, right
  denominator, right interval type, right population.

Most extraction errors found so far were **I**, not **T**.

|                                              | Count | T done | I done          |
| -------------------------------------------- | ----- | ------ | --------------- |
| **P1** — quoted in a Part 2 rationale | 54    | —     | 0 fully cleared |
| All observations                             | 225   | 0      | 0               |

**Start with P1.** Those are the numbers that actually set a range; the rest is
corroboration and a small error in them changes nothing.

Priority is derived automatically: **P1** the value is quoted verbatim in a Part 2
rationale; **P2** the paper is listed in a Part 2 `sources:`; **P3** corroboration.

---

## `lessler2009lancetid`

[10.1016/S1473-3099(09)70069-6](https://doi.org/10.1016/S1473-3099(09)70069-6) · `PMC4327893` · verification: full-text

*Where things live:* Results, per-pathogen subsections; method in Methods "Pooled analysis"

| T   | I   | Pri | Parameter                                                              | Value                 | Source | Notes                                                          | key                                                                      |
| --- | --- | --- | ---------------------------------------------------------------------- | --------------------- | ------ | -------------------------------------------------------------- | ------------------------------------------------------------------------ |
| [x] | [ ] | P1  | **incubation_period**<sub>pathogen=SARS-CoV</sub>                | 4.0 [3.6, 4.4] day    | pooled |                                                                | `lessler2009lancetid::incubation_period::SARS-CoV::4.0`                |
| [x] | [ ] | P1  | **incubation_period**<sub>pathogen=influenza-B</sub>             | 0.6 [0.5, 0.6] day    | pooled | ⚠ both studies define onset as first fever; likely biased LOW | `lessler2009lancetid::incubation_period::influenza-B::0.6`             |
| [x] | [ ] | P1  | **incubation_period**<sub>pathogen=measles</sub>                 | 12.5 [11.8, 13.3] day | pooled | ⚠ Results text gives CI 11.8-13.2; abstract gives 13.3        | `lessler2009lancetid::incubation_period::measles::12.5`                |
| [x] | [ ] | P1  | **incubation_period**<sub>pathogen=parainfluenza</sub>           | 2.6 [2.1, 3.1] day    | pooled |                                                                | `lessler2009lancetid::incubation_period::parainfluenza::2.6`           |
| [ ] | [ ] | P2  | incubation_period<sub>pathogen=adenovirus</sub>                        | 5.6 [4.8, 6.3] day    | pooled | ⚠ single-experimental-study                                   | `lessler2009lancetid::incubation_period::adenovirus::5.6`              |
| [x] | [ ] | P2  | incubation_period<sub>pathogen=human-coronavirus</sub>                 | 3.2 [2.8, 3.7] day    | pooled | ⚠ MLE did not converge; Bayesian estimate                     | `lessler2009lancetid::incubation_period::human-coronavirus::3.2`       |
| [x] | [ ] | P2  | incubation_period<sub>pathogen=influenza-A</sub>                       | 1.4 [1.3, 1.5] day    | pooled |                                                                | `lessler2009lancetid::incubation_period::influenza-A::1.4`             |
| [ ] | [ ] | P2  | incubation_period<sub>pathogen=influenza-A, analysis=sensitivity</sub> | 1.9 [1.8, 2.0] day    | pooled | excluding one influential study; a 36% shift                   | `lessler2009lancetid::incubation_period::influenza-A/sensitivity::1.9` |
| [x] | [ ] | P2  | incubation_period<sub>pathogen=RSV</sub>                               | 4.4 [3.9, 4.9] day    | pooled |                                                                | `lessler2009lancetid::incubation_period::RSV::4.4`                     |
| [x] | [ ] | P2  | incubation_period<sub>pathogen=rhinovirus</sub>                        | 1.9 [1.4, 2.4] day    | pooled |                                                                | `lessler2009lancetid::incubation_period::rhinovirus::1.9`              |

## `wu2022jamanetworkopen`

[10.1001/jamanetworkopen.2022.28008](https://doi.org/10.1001/jamanetworkopen.2022.28008) · `PMC9396366` · verification: full-text

*Where things live:* Results "Pooled Average Estimate"; variant strata Results + Fig 2; age/severity Fig 3-4

| T   | I   | Pri | Parameter                                             | Value                 | Source | Notes                                            | key                                                              |
| --- | --- | --- | ----------------------------------------------------- | --------------------- | ------ | ------------------------------------------------ | ---------------------------------------------------------------- |
| [x] | [ ] | P1  | **incubation_period**<sub>variant=alpha</sub>   | 5.0 [4.94, 5.06] day  | fitted | ⚠ single primary estimate, not pooled           | `wu2022jamanetworkopen::incubation_period::alpha::5.0`         |
| [x] | [ ] | P1  | **incubation_period**<sub>variant=omicron</sub> | 3.42 [2.88, 3.96] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::omicron::3.42`      |
| [x] | [ ] | P2  | incubation_period<sub>variant=overall</sub>           | 6.57 [6.26, 6.88] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::overall::6.57`      |
| [x] | [ ] | P2  | incubation_period<sub>variant=wild-type</sub>         | 6.65 [6.31, 6.99] day | pooled | most relevant row for an ancestral-lineage model | `wu2022jamanetworkopen::incubation_period::wild-type::6.65`    |
| [x] | [ ] | P2  | incubation_period<sub>variant=beta</sub>              | 4.5 [1.83, 7.17] day  | fitted | ⚠ single study, n=10                            | `wu2022jamanetworkopen::incubation_period::beta::4.5`          |
| [x] | [ ] | P2  | incubation_period<sub>variant=delta</sub>             | 4.41 [3.76, 5.05] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::delta::4.41`        |
| [x] | [ ] | P2  | incubation_period<sub>stratum=age-over-60</sub>       | 7.43 [5.75, 9.11] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::age-over-60::7.43`  |
| [x] | [ ] | P2  | incubation_period<sub>stratum=age-under-18</sub>      | 8.82 [8.19, 9.45] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::age-under-18::8.82` |
| [x] | [ ] | P2  | incubation_period<sub>stratum=nonsevere</sub>         | 6.99 [6.07, 7.92] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::nonsevere::6.99`    |
| [x] | [ ] | P2  | incubation_period<sub>stratum=severe</sub>            | 6.69 [4.53, 8.85] day | pooled |                                                  | `wu2022jamanetworkopen::incubation_period::severe::6.69`       |

## `mcaloon2020bmjopen`

[10.1136/bmjopen-2020-039652](https://doi.org/10.1136/bmjopen-2020-039652) · `PMC7430485` · verification: full-text

*Where things live:* mu/sigma -> Results + Figs 1-2 forest plots; percentiles -> Table 2; inputs -> Table 1

| T   | I   | Pri | Parameter                                                 | Value                           | Source | Notes                                                              | key                                                                   |
| --- | --- | --- | --------------------------------------------------------- | ------------------------------- | ------ | ------------------------------------------------------------------ | --------------------------------------------------------------------- |
| [x] | [ ] | P3  | incubation_lognormal_mu                                   | 1.63 [1.51, 1.75] dimensionless | pooled |                                                                    | `mcaloon2020bmjopen::incubation_lognormal_mu::1.63`                 |
| [x] | [ ] | P3  | incubation_lognormal_mu<sub>analysis=sensitivity</sub>    | 1.58 [1.51, 1.64] dimensionless | pooled | excluding Backer and Ma; I2 = 0% for both parameters               | `mcaloon2020bmjopen::incubation_lognormal_mu::sensitivity::1.58`    |
| [x] | [ ] | P3  | incubation_lognormal_sigma                                | 0.5 [0.46, 0.55] dimensionless  | pooled | ⚠ Conclusion section states 0.45-0.55; Results/abstract 0.46-0.55 | `mcaloon2020bmjopen::incubation_lognormal_sigma::0.5`               |
| [x] | [ ] | P3  | incubation_lognormal_sigma<sub>analysis=sensitivity</sub> | 0.47 [0.42, 0.53] dimensionless | pooled | same sensitivity fit; implies mean 5.48, median 4.85               | `mcaloon2020bmjopen::incubation_lognormal_sigma::sensitivity::0.47` |
| [x] | [ ] | P3  | incubation_period_mean                                    | 5.8 min-max [5.0, 6.7] day      | pooled |                                                                    | `mcaloon2020bmjopen::incubation_period_mean::5.8`                   |
| [x] | [ ] | P3  | incubation_period_median                                  | 5.1 min-max [4.53, 5.75] day    | pooled |                                                                    | `mcaloon2020bmjopen::incubation_period_median::5.1`                 |
| [ ] | [ ] | P3  | incubation_period_p95                                     | 11.6 min-max [9.49, 14.2] day   | pooled |                                                                    | `mcaloon2020bmjopen::incubation_period_p95::11.6`                   |

incubation_period_p95 is reported as 11.7, not 11.6.

## `rai2021jpublichealth`

[10.1007/s10389-021-01478-1](https://doi.org/10.1007/s10389-021-01478-1) · `PMC7901514` · verification: full-text

*Where things live:* Results "Summary statistics for meta-analysis" (Table 2 / forest plot)

| T   | I   | Pri | Parameter                                        | Value                 | Source | Notes                                                                           | key                                                                   |
| --- | --- | --- | ------------------------------------------------ | --------------------- | ------ | ------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| [x] | [ ] | P2  | incubation_period<sub>model=random-effects</sub> | 5.74 [5.18, 6.3] day  | pooled |                                                                                 | `rai2021jpublichealth::incubation_period::random-effects::5.74`     |
| [x] | [ ] | P2  | incubation_period<sub>model=fixed-effects</sub>  | 5.12 [5.01, 5.22] day | pooled | 0.6 d lower with a CI ~5x narrower; second worked example of Provenance point 1 | `rai2021jpublichealth::incubation_period::fixed-effects::5.12`      |
| [x] | [ ] | P2  | incubation_period                                | [3.9, 8.98] day       | pooled | Ki n=7 to Xiao n=2555                                                           | `rai2021jpublichealth::incubation_period::study-range::[3.9, 8.98]` |

## `alene2021bmcid`

[10.1186/s12879-021-05950-x](https://doi.org/10.1186/s12879-021-05950-x) · `PMC7948654` · verification: full-text

*Where things live:* Results "Pooled average estimate of serial interval and incubation period", Figs 2-3

| T   | I   | Pri | Parameter                   | Value              | Source | Notes | key                                        |
| --- | --- | --- | --------------------------- | ------------------ | ------ | ----- | ------------------------------------------ |
| [x] | [ ] | P1  | **incubation_period** | 6.5 [5.9, 7.1] day | pooled |       | `alene2021bmcid::incubation_period::6.5` |
| [x] | [ ] | P2  | serial_interval             | 5.2 [4.9, 5.5] day | pooled |       | `alene2021bmcid::serial_interval::5.2`   |

## `xu2023bmcmed`

[10.1186/s12916-023-03070-8](https://doi.org/10.1186/s12916-023-03070-8) · `PMC10541713` · verification: full-text

*Where things live:* Results, per-outcome sections; forest plots Figs S1/S3/S5/S7

| T   | I   | Pri | Parameter                                                  | Value                 | Source | Notes                                                               | key                                                             |
| --- | --- | --- | ---------------------------------------------------------- | --------------------- | ------ | ------------------------------------------------------------------- | --------------------------------------------------------------- |
| [x] | [ ] | P1  | **incubation_period**<sub>variant=ancestral</sub>    | 6.5 [5.88, 7.12] day  | pooled |                                                                     | `xu2023bmcmed::incubation_period::ancestral::6.5`             |
| [x] | [ ] | P1  | **incubation_period**<sub>variant=omicron-BA.1</sub> | 3.49 [3.13, 4.86] day | pooled |                                                                     | `xu2023bmcmed::incubation_period::omicron-BA.1::3.49`         |
| [x] | [ ] | P2  | generation_time_intrinsic<sub>variant=alpha</sub>          | 5.86 [5.47, 6.26] day | pooled |                                                                     | `xu2023bmcmed::generation_time_intrinsic::alpha::5.86`        |
| [x] | [ ] | P2  | generation_time_intrinsic<sub>variant=delta</sub>          | 5.67 [3.79, 7.55] day | pooled |                                                                     | `xu2023bmcmed::generation_time_intrinsic::delta::5.67`        |
| [x] | [ ] | P2  | generation_time_intrinsic<sub>variant=omicron-BA.1</sub>   | 6.84 [5.72, 8.6] day  | fitted | ⚠ single Italian study; 'a pooled mean estimate was not warranted' | `xu2023bmcmed::generation_time_intrinsic::omicron-BA.1::6.84` |
| [x] | [ ] | P2  | generation_time_realized<sub>variant=ancestral</sub>       | 4.95 [4.3, 5.61] day  | pooled |                                                                     | `xu2023bmcmed::generation_time_realized::ancestral::4.95`     |
| [x] | [ ] | P2  | generation_time_realized<sub>variant=alpha</sub>           | 4.35 [3.91, 4.8] day  | pooled |                                                                     | `xu2023bmcmed::generation_time_realized::alpha::4.35`         |
| [x] | [ ] | P2  | generation_time_realized<sub>variant=delta</sub>           | 3.65 [3.25, 4.05] day | pooled |                                                                     | `xu2023bmcmed::generation_time_realized::delta::3.65`         |
| [x] | [ ] | P2  | generation_time_realized<sub>variant=omicron-BA.1</sub>    | 2.99 [2.48, 3.49] day | pooled |                                                                     | `xu2023bmcmed::generation_time_realized::omicron-BA.1::2.99`  |
| [x] | [ ] | P2  | incubation_period<sub>variant=alpha</sub>                  | 4.92 [4.53, 5.3] day  | pooled |                                                                     | `xu2023bmcmed::incubation_period::alpha::4.92`                |
| [x] | [ ] | P2  | incubation_period<sub>variant=delta</sub>                  | 4.63 [4.11, 5.15] day | pooled |                                                                     | `xu2023bmcmed::incubation_period::delta::4.63`                |
| [x] | [ ] | P2  | incubation_period<sub>variant=omicron-all</sub>            | 3.63 [3.25, 4.02] day | pooled |                                                                     | `xu2023bmcmed::incubation_period::omicron-all::3.63`          |
| [x] | [ ] | P2  | serial_interval<sub>variant=ancestral</sub>                | 4.82 [4.5, 5.14] day  | pooled |                                                                     | `xu2023bmcmed::serial_interval::ancestral::4.82`              |
| [x] | [ ] | P2  | serial_interval<sub>variant=delta</sub>                    | 3.59 [3.26, 3.92] day | pooled |                                                                     | `xu2023bmcmed::serial_interval::delta::3.59`                  |
| [x] | [ ] | P2  | serial_interval<sub>variant=omicron-BA.1</sub>             | 3.21 [2.94, 3.48] day | pooled |                                                                     | `xu2023bmcmed::serial_interval::omicron-BA.1::3.21`           |
| [x] | [ ] | P2  | serial_interval<sub>variant=omicron-BA.5</sub>             | 2.37 [1.71, 3.04] day | pooled |                                                                     | `xu2023bmcmed::serial_interval::omicron-BA.5::2.37`           |

## `he2020jmedvirol`

[10.1002/jmv.26041](https://doi.org/10.1002/jmv.26041) · `PMC7283745` · verification: ⚠️ **ABSTRACT ONLY**

> Full text was not retrievable. These values rest on the abstract alone —
> the highest-risk rows in the file. If you have journal access, this is
> where checking pays off most.

*Where things live:* Abstract only

| T   | I   | Pri | Parameter             | Value                          | Source | Notes                                           | key                                              |
| --- | --- | --- | --------------------- | ------------------------------ | ------ | ----------------------------------------------- | ------------------------------------------------ |
| [x] | [ ] | P3  | R0                    | 3.15 [2.41, 3.9] dimensionless | pooled |                                                 | `he2020jmedvirol::R0::3.15`                    |
| [x] | [ ] | P3  | asymptomatic_fraction | 0.46 [0.1848, 0.736] fraction  | pooled | ⚠ denominator and numerator definition unknown | `he2020jmedvirol::asymptomatic_fraction::0.46` |
| [x] | [ ] | P3  | incubation_period     | 5.08 [4.77, 5.39] day          | pooled |                                                 | `he2020jmedvirol::incubation_period::5.08`     |

## `cevik2021lancetmicrobe`

[10.1016/S2666-5247(20)30172-5](https://doi.org/10.1016/S2666-5247(20)30172-5) · `PMC7837230` · verification: full-text

*Where things live:* shedding durations -> Results para 4; isolation studies -> Results "live virus"; 10-day recommendation -> Discussion para 1

| T   | I   | Pri | Parameter                                                                             | Value                 | Source | Notes                                                                            | key                                                                                   |
| --- | --- | --- | ------------------------------------------------------------------------------------- | --------------------- | ------ | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [ ] | [ ] | P1  | **asymptomatic_clearance_faster**                                               | True boolean          | fitted | direct evidence that gamma_A > gamma_I; similar initial viral loads but faster c | `cevik2021lancetmicrobe::asymptomatic_clearance_faster::True`                       |
| [ ] | [ ] | P1  | **recommended_infectious_period**<sub>pathogen=SARS-CoV-2</sub>                 | 10 day                | fitted | authors' operational recommendation for non-severe cases                         | `cevik2021lancetmicrobe::recommended_infectious_period::SARS-CoV-2::10`             |
| [x] | [ ] | P1  | **rna_shedding_duration**<sub>site=upper-respiratory, pathogen=SARS-CoV-2</sub> | 17.0 [15.5, 18.6] day | pooled | ⚠ NOT-an-infectious-period                                                      | `cevik2021lancetmicrobe::rna_shedding_duration::upper-respiratory/SARS-CoV-2::17.0` |
| [x] | [ ] | P1  | **viable_virus_max_duration**<sub>pathogen=SARS-CoV-2</sub>                     | 9 day                 | fitted | ⚠ day 8 in 3 studies, day 9 in 2; only 11 studies attempted isolation           | `cevik2021lancetmicrobe::viable_virus_max_duration::SARS-CoV-2::9`                  |
| [x] | [ ] | P2  | rna_shedding_duration<sub>site=lower-respiratory, pathogen=SARS-CoV-2</sub>           | 14.6 [9.3, 20.0] day  | pooled |                                                                                  | `cevik2021lancetmicrobe::rna_shedding_duration::lower-respiratory/SARS-CoV-2::14.6` |
| [x] | [ ] | P2  | rna_shedding_duration<sub>site=stool, pathogen=SARS-CoV-2</sub>                       | 17.2 [14.4, 20.1] day | pooled |                                                                                  | `cevik2021lancetmicrobe::rna_shedding_duration::stool/SARS-CoV-2::17.2`             |
| [x] | [ ] | P2  | rna_shedding_duration<sub>site=serum, pathogen=SARS-CoV-2</sub>                       | 16.6 [3.6, 29.7] day  | pooled | ⚠ very-wide-CI                                                                  | `cevik2021lancetmicrobe::rna_shedding_duration::serum/SARS-CoV-2::16.6`             |
| [x] | [ ] | P2  | rna_shedding_duration<sub>site=upper-respiratory, pathogen=MERS-CoV</sub>             | 15.3 [11.6, 19.0] day | pooled |                                                                                  | `cevik2021lancetmicrobe::rna_shedding_duration::upper-respiratory/MERS-CoV::15.3`   |
| [x] | [ ] | P2  | rna_shedding_duration<sub>site=lower-respiratory, pathogen=MERS-CoV</sub>             | 16.3 [13.8, 18.9] day | pooled |                                                                                  | `cevik2021lancetmicrobe::rna_shedding_duration::lower-respiratory/MERS-CoV::16.3`   |
| [x] | [ ] | P2  | viral_load_peak_day<sub>pathogen=SARS-CoV-2</sub>                                     | [1, 7] day            | fitted |                                                                                  | `cevik2021lancetmicrobe::viral_load_peak_day::SARS-CoV-2::[1, 7]`                   |
| [x] | [ ] | P2  | viral_load_peak_day<sub>pathogen=SARS-CoV</sub>                                       | [10, 14] day          | fitted |                                                                                  | `cevik2021lancetmicrobe::viral_load_peak_day::SARS-CoV::[10, 14]`                   |
| [x] | [ ] | P2  | viral_load_peak_day<sub>pathogen=MERS-CoV</sub>                                       | [7, 10] day           | fitted |                                                                                  | `cevik2021lancetmicrobe::viral_load_peak_day::MERS-CoV::[7, 10]`                    |

## `byrne2020bmjopen`

[10.1136/bmjopen-2020-039856](https://doi.org/10.1136/bmjopen-2020-039856) · `PMC7409948` · verification: full-text

| T   | I   | Pri | Parameter                                                               | Value                      | Source          | Notes                                                                            | key                                                                         |
| --- | --- | --- | ----------------------------------------------------------------------- | -------------------------- | --------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=asymptomatic-at-diagnosis</sub> | 9.5 IQR [3.5, 13.0] day    | narrative-range | ⚠ single-study-basis                                                            | `byrne2020bmjopen::infectious_period::asymptomatic-at-diagnosis::9.5`     |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=never-symptomatic</sub>         | 6.0 IQR [2.0, 12.0] day    | narrative-range | the 'true asymptomatic' median                                                   | `byrne2020bmjopen::infectious_period::never-symptomatic::6.0`             |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=asymptomatic-normal-CT</sub>    | 4.0 day                    | narrative-range |                                                                                  | `byrne2020bmjopen::infectious_period::asymptomatic-normal-CT::4.0`        |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=symptomatic</sub>               | 9.3 [7.8, 10.0] day        | fitted          | 2.3 d pre-onset + 7 d post-onset                                                 | `byrne2020bmjopen::infectious_period::symptomatic/He et al.::9.3`         |
| [ ] | [ ] | P1  | **infectious_period**<sub>stratum=symptomatic</sub>               | 5.0 IQR [2, 9] day         | fitted          |                                                                                  | `byrne2020bmjopen::infectious_period::symptomatic/Ma et al.::5.0`         |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=asymptomatic</sub>              | 7.25 [5.91, 8.69] day      | fitted          |                                                                                  | `byrne2020bmjopen::infectious_period::asymptomatic/Ma et al.::7.25`       |
| [x] | [ ] | P1  | **infectiousness_start_rel_onset**                                | -2.3 [-3.0, -0.8] day      | fitted          | THE correct statistic for deriving sigma; see 4.1                                | `byrne2020bmjopen::infectiousness_start_rel_onset::He et al.::-2.3`       |
| [x] | [ ] | P1  | **latent_period_upper_limit**                                     | 2.52 day                   | fitted          |                                                                                  | `byrne2020bmjopen::latent_period_upper_limit::Ma et al.::2.52`            |
| [ ] | [ ] | P2  | infectious_period                                                       | [3, 20] day                | assumed         | Li 3.45 (3.19-3.72); Lourenco 3-5; Zhu 12.5; Tuite 6-6.5 fixed; Lavezzo 2 fixed; | `byrne2020bmjopen::infectious_period::model-based-posteriors::[3, 20]`    |
| [x] | [ ] | P2  | infectiousness_peak_rel_onset                                           | -0.7 [-2.0, 0.2] day       | fitted          |                                                                                  | `byrne2020bmjopen::infectiousness_peak_rel_onset::He et al.::-0.7`        |
| [x] | [ ] | P2  | onset_to_discharge_or_death                                             | 18.1 [15.1, 21.0] day      | pooled          | ⚠ maximal-not-typical                                                           | `byrne2020bmjopen::onset_to_discharge_or_death::18.1`                     |
| [x] | [ ] | P2  | onset_to_two_negative_pcr<sub>model=random-effects</sub>                | 13.4 [10.9, 15.8] day      | pooled          | ⚠ overstates-infectiousness                                                     | `byrne2020bmjopen::onset_to_two_negative_pcr::random-effects::13.4`       |
| [ ] | [ ] | P2  | presymptomatic_infectious_period                                        | ['<1', 4] day              | narrative-range | paper: 'cautiously approximating to 2 days, on average'; models use 0.5-2.4 d    | `byrne2020bmjopen::presymptomatic_infectious_period::['<1', 4]`           |
| [x] | [ ] | P2  | presymptomatic_transmission_fraction                                    | 0.44 [0.25, 0.69] fraction | fitted          |                                                                                  | `byrne2020bmjopen::presymptomatic_transmission_fraction::He et al.::0.44` |
| [x] | [ ] | P2  | viable_virus_duration                                                   | [3, 8] day                 | fitted          | independent corroboration of the Cevik day-9 ceiling                             | `byrne2020bmjopen::viable_virus_duration::Wolfel et al.::[3, 8]`          |

*Where things live:* asymptomatic IP -> Table 1 (T5) + Results + Conclusion; presymptomatic -> Table 2 (T3); 13.4 d -> Results; model-based -> Table 3

## `buitragogarcia2022plosmed`

[10.1371/journal.pmed.1003987](https://doi.org/10.1371/journal.pmed.1003987) · `PMC9135333` · verification: full-text

*Where things live:* fractions -> Results "Proportion of asymptomatic SARS-CoV-2" + Fig 2; SAR -> Results review question 2 + Figs 4-5

| T   | I   | Pri | Parameter                                                                | Value                                                      | Source | Notes                                             | key                                                                                         |
| --- | --- | --- | ------------------------------------------------------------------------ | ---------------------------------------------------------- | ------ | ------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **asymptomatic_fraction**<sub>subset=contact-investigations</sub>  | 0.16 [0.09, 0.27] fraction                                 | pooled |                                                   | `buitragogarcia2022plosmed::asymptomatic_fraction::contact-investigations::0.16`          |
| [x] | [ ] | P1  | **asymptomatic_fraction**<sub>subset=outbreak-investigations</sub> | 0.2 [0.15, 0.28] fraction                                  | pooled |                                                   | `buitragogarcia2022plosmed::asymptomatic_fraction::outbreak-investigations::0.2`          |
| [x] | [ ] | P1  | **relative_sar_asymptomatic_vs_symptomatic**                       | 0.32 [0.16, 0.64] PI [0.11, 0.95] risk-ratio               | pooled |                                                   | `buitragogarcia2022plosmed::relative_sar_asymptomatic_vs_symptomatic::0.32`               |
| [x] | [ ] | P1  | **relative_sar_presymptomatic_vs_symptomatic**                     | 1.0 [0.37, 2.71] PI [0.11, 9.12] risk-ratio                | pooled |                                                   | `buitragogarcia2022plosmed::relative_sar_presymptomatic_vs_symptomatic::1.0`              |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=all-studies</sub>                       | [0.14, 0.5] PI [0.02, 0.9] fraction                        | pooled |                                                   | `buitragogarcia2022plosmed::asymptomatic_fraction::all-studies::[0.14, 0.5]`              |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=screened-populations</sub>              | [0.2, 0.65] PI [0.04, 0.94] fraction                       | pooled |                                                   | `buitragogarcia2022plosmed::asymptomatic_fraction::screened-populations::[0.2, 0.65]`     |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=contact-tracing</sub>                   | 0.19 [0.15, 0.25] PI [0.02, 0.7] IQR [0.08, 0.37] fraction | pooled |                                                   | `buitragogarcia2022plosmed::asymptomatic_fraction::contact-tracing::0.19`                 |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=screening-institutional</sub>           | [0.26, 0.67] PI [0.05, 0.93] fraction                      | pooled |                                                   | `buitragogarcia2022plosmed::asymptomatic_fraction::screening-institutional::[0.26, 0.67]` |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=screening-low-info-bias</sub>           | 0.29 [0.2, 0.42] fraction                                  | pooled | vs 0.47 (0.37-0.57) for unclear/high bias, p=0.03 | `buitragogarcia2022plosmed::asymptomatic_fraction::screening-low-info-bias::0.29`         |
| [x] | [ ] | P2  | relative_sar_asymptomatic_vs_presymptomatic                              | 0.19 [0.02, 1.46] risk-ratio                               | pooled |                                                   | `buitragogarcia2022plosmed::relative_sar_asymptomatic_vs_presymptomatic::0.19`            |



## `buitragogarcia2020plosmed`

[10.1371/journal.pmed.1003346](https://doi.org/10.1371/journal.pmed.1003346) · `PMC7508369` · verification: full-text

*Where things live:* 20% -> Results para 1 + Abstract; stated prob_sym -> Discussion; SAR -> Results "Secondary attack rate" + Fig 5

| T   | I   | Pri | Parameter                                                             | Value                                      | Source | Notes                                                                            | key                                                                                   |
| --- | --- | --- | --------------------------------------------------------------------- | ------------------------------------------ | ------ | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **asymptomatic_fraction**<sub>subset=overall</sub>              | 0.2 [0.17, 0.25] PI [0.03, 0.67] fraction  | pooled |                                                                                  | `buitragogarcia2020plosmed::asymptomatic_fraction::overall::0.2`                    |
| [x] | [ ] | P1  | **asymptomatic_fraction**<sub>stratum=hospitalised-adults</sub> | 0.11 [0.06, 0.19] fraction                 | pooled |                                                                                  | `buitragogarcia2020plosmed::asymptomatic_fraction::hospitalised-adults::0.11`       |
| [x] | [ ] | P1  | **relative_sar_asymptomatic_vs_symptomatic**                    | 0.35 [0.1, 1.27] risk-ratio                | pooled |                                                                                  | `buitragogarcia2020plosmed::relative_sar_asymptomatic_vs_symptomatic::0.35`         |
| [x] | [ ] | P1  | **relative_sar_presymptomatic_vs_symptomatic**                  | 0.63 [0.18, 2.26] risk-ratio               | pooled |                                                                                  | `buitragogarcia2020plosmed::relative_sar_presymptomatic_vs_symptomatic::0.63`       |
| [x] | [ ] | P1  | **symptomatic_fraction**                                        | 0.8 [0.75, 0.83] fraction                  | pooled | STATED BY THE AUTHORS: 'the proportion that will go on to develop symptoms can b | `buitragogarcia2020plosmed::symptomatic_fraction::0.8`                              |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=screened-and-followed</sub>          | 0.31 [0.26, 0.37] PI [0.24, 0.38] fraction | pooled |                                                                                  | `buitragogarcia2020plosmed::asymptomatic_fraction::screened-and-followed::0.31`     |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=single-family-clusters</sub>         | 0.34 [0.26, 0.44] PI [0.25, 0.45] fraction | pooled |                                                                                  | `buitragogarcia2020plosmed::asymptomatic_fraction::single-family-clusters::0.34`    |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>subset=aggregated-close-contacts</sub>      | 0.14 [0.08, 0.23] PI [0.02, 0.53] fraction | pooled |                                                                                  | `buitragogarcia2020plosmed::asymptomatic_fraction::aggregated-close-contacts::0.14` |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=hospitalised-children</sub>         | 0.27 [0.22, 0.32] fraction                 | pooled |                                                                                  | `buitragogarcia2020plosmed::asymptomatic_fraction::hospitalised-children::0.27`     |
| [x] | [ ] | P2  | asymptomatic_fraction                                                 | 0.179 [0.155, 0.202] fraction              | fitted | right-censoring-adjusted Bayesian estimate; methodologically the cleanest single | `buitragogarcia2020plosmed::asymptomatic_fraction::0.179`                           |

## `ma2021jamanetworkopen`

[10.1001/jamanetworkopen.2021.37257](https://doi.org/10.1001/jamanetworkopen.2021.37257) · `PMC8672238` · verification: full-text

*Where things live:* Results "Percentage of Asymptomatic Infections Among the Confirmed Population"

| T   | I   | Pri | Parameter                                              | Value                            | Source | Notes                                              | key                                                                                 |
| --- | --- | --- | ------------------------------------------------------ | -------------------------------- | ------ | -------------------------------------------------- | ----------------------------------------------------------------------------------- |
| [x] | [ ] | P2  | asymptomatic_fraction                                  | 0.405 [0.335, 0.475] fraction    | pooled | ⚠ at-testing-numerator                            | `ma2021jamanetworkopen::asymptomatic_fraction::confirmed-cases::0.405`            |
| [x] | [ ] | P2  | asymptomatic_fraction                                  | 0.4447 fraction                  | pooled | vs cohort 0.4096 - the design artefact, quantified | `ma2021jamanetworkopen::asymptomatic_fraction::confirmed/cross-sectional::0.4447` |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=close-contacts</sub> | 0.2694 [0.085, 0.4538] fraction  | pooled |                                                    | `ma2021jamanetworkopen::asymptomatic_fraction::close-contacts/confirmed::0.2694`  |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=pregnant-women</sub> | 0.5411 [0.3916, 0.6905] fraction | pooled |                                                    | `ma2021jamanetworkopen::asymptomatic_fraction::pregnant-women/confirmed::0.5411`  |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=travellers</sub>     | 0.5291 [0.3608, 0.6973] fraction | pooled |                                                    | `ma2021jamanetworkopen::asymptomatic_fraction::travellers/confirmed::0.5291`      |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=nursing-home</sub>   | 0.4753 [0.3636, 0.587] fraction  | pooled |                                                    | `ma2021jamanetworkopen::asymptomatic_fraction::nursing-home/confirmed::0.4753`    |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=hcw-inpatients</sub> | 0.3001 [0.2113, 0.3888] fraction | pooled |                                                    | `ma2021jamanetworkopen::asymptomatic_fraction::hcw-inpatients/confirmed::0.3001`  |
| [ ] | [ ] | P2  | prevalence_asymptomatic                                | 0.0025 [0.0023, 0.0027] fraction | pooled | ⚠ NOT-an-asymptomatic-fraction                    | `ma2021jamanetworkopen::prevalence_asymptomatic::all-tested::0.0025`              |

## `he2021jmedvirol`

[10.1002/jmv.26326](https://doi.org/10.1002/jmv.26326) · `PMC7404334` · verification: ⚠️ **ABSTRACT ONLY**

> Full text was not retrievable. These values rest on the abstract alone —
> the highest-risk rows in the file. If you have journal access, this is
> where checking pays off most.

*Where things live:* Abstract only

| T   | I   | Pri | Parameter                                        | Value                         | Source | Notes                   | key                                                                        |
| --- | --- | --- | ------------------------------------------------ | ----------------------------- | ------ | ----------------------- | -------------------------------------------------------------------------- |
| [x] | [ ] | P2  | asymptomatic_fraction                            | 0.156 [0.101, 0.23] fraction  | pooled | ⚠ at-testing-numerator | `he2021jmedvirol::asymptomatic_fraction::0.156`                          |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=children</sub> | 0.277 [0.164, 0.427] fraction | pooled |                         | `he2021jmedvirol::asymptomatic_fraction::children::0.277`                |
| [x] | [ ] | P2  | presymptomatic_share_of_initially_asymptomatic   | 0.489 [0.316, 0.662] fraction | pooled |                         | `he2021jmedvirol::presymptomatic_share_of_initially_asymptomatic::0.489` |

## `shang2022vaccines`

[10.3390/vaccines10071049](https://doi.org/10.3390/vaccines10071049) · `PMC9321237` · verification: full-text

*Where things live:* Results 3.2 + Abstract; subgroups Results 3.3

| T   | I   | Pri | Parameter                                                                | Value                            | Source | Notes                                                      | key                                                                                   |
| --- | --- | --- | ------------------------------------------------------------------------ | -------------------------------- | ------ | ---------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [x] | [ ] | P2  | asymptomatic_fraction                                                    | 0.324 [0.253, 0.3951] fraction   | pooled | ⚠ at-testing-numerator                                    | `shang2022vaccines::asymptomatic_fraction::0.324`                                   |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=studies-median-age-under-20</sub>      | 0.4375 [0.3845, 0.4905] fraction | pooled | studies whose median age was <20, not individuals under 20 | `shang2022vaccines::asymptomatic_fraction::studies-median-age-under-20::0.4375`     |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=vaccine-coverage-over-80pct</sub>      | 0.3593 [0.2536, 0.4651] fraction | pooled |                                                            | `shang2022vaccines::asymptomatic_fraction::vaccine-coverage-over-80pct::0.3593`     |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=developing-countries</sub>             | 0.3893 [0.1975, 0.5811] fraction | pooled |                                                            | `shang2022vaccines::asymptomatic_fraction::developing-countries::0.3893`            |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=developed-countries</sub>              | 0.2866 [0.2069, 0.3663] fraction | pooled |                                                            | `shang2022vaccines::asymptomatic_fraction::developed-countries::0.2866`             |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>analysis=sensitivity-exclude-low-quality</sub> | 0.3748 [0.2779, 0.4716] fraction | pooled |                                                            | `shang2022vaccines::asymptomatic_fraction::sensitivity-exclude-low-quality::0.3748` |

## `yu2022jmedvirol`

[10.1002/jmv.28066](https://doi.org/10.1002/jmv.28066) · `PMC9538850` · verification: ⚠️ **ABSTRACT ONLY**

> Full text was not retrievable. These values rest on the abstract alone —
> the highest-risk rows in the file. If you have journal access, this is
> where checking pays off most.

*Where things live:* Abstract only

| T   | I   | Pri | Parameter                                       | Value                         | Source | Notes                                      | key                                                        |
| --- | --- | --- | ----------------------------------------------- | ----------------------------- | ------ | ------------------------------------------ | ---------------------------------------------------------- |
| [x] | [ ] | P3  | asymptomatic_fraction<sub>variant=omicron</sub> | 0.255 [0.17, 0.382] fraction  | pooled | ⚠ disjoint study set from the Delta row   | `yu2022jmedvirol::asymptomatic_fraction::omicron::0.255` |
| [x] | [ ] | P3  | asymptomatic_fraction<sub>variant=delta</sub>   | 0.084 [0.044, 0.162] fraction | pooled | ⚠ disjoint study set from the Omicron row | `yu2022jmedvirol::asymptomatic_fraction::delta::0.084`   |
| [x] | [ ] | P3  | nonsevere_fraction<sub>variant=omicron</sub>    | 0.979 [0.971, 0.987] fraction | pooled |                                            | `yu2022jmedvirol::nonsevere_fraction::omicron::0.979`    |
| [x] | [ ] | P3  | nonsevere_fraction<sub>variant=delta</sub>      | 0.914 [0.87, 0.96] fraction   | pooled |                                            | `yu2022jmedvirol::nonsevere_fraction::delta::0.914`      |

## `yaneslane2020plosone`

[10.1371/journal.pone.0241536](https://doi.org/10.1371/journal.pone.0241536) · `PMC7608887` · verification: full-text

*Where things live:* Table 4; narrative ranges in Results

| T   | I   | Pri | Parameter                                                                               | Value                         | Source | Notes                                                 | key                                                                                             |
| --- | --- | --- | --------------------------------------------------------------------------------------- | ----------------------------- | ------ | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=nursing-home-residents, timing=at-testing</sub>       | 0.536 [0.42, 0.647] fraction  | pooled | ⚠ at-testing-numerator                               | `yaneslane2020plosone::asymptomatic_fraction::nursing-home-residents/at-testing::0.536`       |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=nursing-home-residents, timing=through-followup</sub> | 0.279 [0.13, 0.498] fraction  | pooled |                                                       | `yaneslane2020plosone::asymptomatic_fraction::nursing-home-residents/through-followup::0.279` |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=obstetric, timing=at-testing</sub>                    | 0.951 [0.451, 0.998] fraction | pooled | ⚠ at-testing-numerator                               | `yaneslane2020plosone::asymptomatic_fraction::obstetric/at-testing::0.951`                    |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=obstetric, timing=through-followup</sub>              | 0.588 [0.488, 0.681] fraction | pooled |                                                       | `yaneslane2020plosone::asymptomatic_fraction::obstetric/through-followup::0.588`              |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>stratum=nursing-home-staff, timing=at-testing</sub>           | 0.469 [0.306, 0.63] fraction  | pooled |                                                       | `yaneslane2020plosone::asymptomatic_fraction::nursing-home-staff/at-testing::0.469`           |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>timing=at-testing</sub>                                       | 0.534 fraction                | fitted | best population-representative datapoint in the paper | `yaneslane2020plosone::asymptomatic_fraction::at-testing::0.534`                              |
| [x] | [ ] | P2  | asymptomatic_fraction<sub>timing=through-followup</sub>                                 | 0.397 fraction                | fitted |                                                       | `yaneslane2020plosone::asymptomatic_fraction::through-followup::0.397`                        |

## `caseybryars2021bmjopen`

[10.1136/bmjopen-2020-041240](https://doi.org/10.1136/bmjopen-2020-041240) · `PMC8245290` · verification: full-text

*Where things live:* Table 2 "A summary of simulation results"; boxplot figure of the 18 distributions

| T    | I   | Pri | Parameter                                                                       | Value                   | Source  | Notes                                                                        | key                                                                                             |
| ---- | --- | --- | ------------------------------------------------------------------------------- | ----------------------- | ------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| [x]  | [ ] | P2  | incubation_period_input                                                         | 5.8 [5.0, 6.7] day      | assumed | McAloon lognormal mu 1.63, sdlog 0.50 - the same entry as mcaloon2020bmjopen | `caseybryars2021bmjopen::incubation_period_input::5.8`                                        |
| [no] | [ ] | P2  | mean_transmission_time_rel_onset<sub>statistic=across-estimate-mean</sub>       | -0.67 day               | pooled  | 13 of 18 are negative; 5 are positive                                        | `caseybryars2021bmjopen::mean_transmission_time_rel_onset::across-estimate-mean::-0.67`       |
| [no] | [ ] | P2  | mean_transmission_time_rel_onset<sub>statistic=across-estimate-median</sub>     | -0.7 day                | pooled  |                                                                              | `caseybryars2021bmjopen::mean_transmission_time_rel_onset::across-estimate-median::-0.7`      |
| [ ]  | [ ] | P2  | mean_transmission_time_rel_onset<sub>statistic=minimum</sub>                    | -2.6 [-3.0, -2.1] day   | fitted  | ⚠ single-setting extreme, NOT a central value                               | `caseybryars2021bmjopen::mean_transmission_time_rel_onset::minimum/Vietnam::-2.6`             |
| [ ]  | [ ] | P2  | mean_transmission_time_rel_onset<sub>statistic=maximum</sub>                    | 1.4 [1.0, 1.8] day      | fitted  | ⚠ single-setting-extreme                                                    | `caseybryars2021bmjopen::mean_transmission_time_rel_onset::maximum/Italy (Vo')::1.4`          |
| [ ]  | [ ] | P2  | median_transmission_time_rel_onset<sub>statistic=across-estimate-mean</sub>     | -0.81 day               | pooled  |                                                                              | `caseybryars2021bmjopen::median_transmission_time_rel_onset::across-estimate-mean::-0.81`     |
| [ ]  | [ ] | P2  | presymptomatic_transmission_fraction<sub>statistic=across-estimate-mean</sub>   | 0.569 fraction          | pooled  |                                                                              | `caseybryars2021bmjopen::presymptomatic_transmission_fraction::across-estimate-mean::0.569`   |
| [ ]  | [ ] | P2  | presymptomatic_transmission_fraction<sub>statistic=across-estimate-median</sub> | 0.563 fraction          | pooled  |                                                                              | `caseybryars2021bmjopen::presymptomatic_transmission_fraction::across-estimate-median::0.563` |
| [ ]  | [ ] | P2  | presymptomatic_transmission_fraction<sub>statistic=range</sub>                  | [0.459, 0.691] fraction | pooled  |                                                                              | `caseybryars2021bmjopen::presymptomatic_transmission_fraction::range::[0.459, 0.691]`         |
| [ ]  | [ ] | P2  | transmission_time_sd                                                            | [3.5, 8.8] day          | fitted  | why the mean is a poor latent-period proxy                                   | `caseybryars2021bmjopen::transmission_time_sd::[3.5, 8.8]`                                    |

## `covid19forecasting2023lancet`

[10.1016/S0140-6736(22)02465-5](https://doi.org/10.1016/S0140-6736(22)02465-5) · `PMC9998097` · verification: full-text

*Where things live:* Results, "When evaluating protection against re-infection as a function of time since infection..."; pooled estimates Results para 4

| T   | I   | Pri | Parameter                                                                           | Value                            | Source | Notes                                                             | key                                                                                               |
| --- | --- | --- | ----------------------------------------------------------------------------------- | -------------------------------- | ------ | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=ancestral-alpha-delta, at_weeks=4</sub>       | 0.852 UI [0.608, 0.96] fraction  | pooled |                                                                   | `covid19forecasting2023lancet::protection_vs_reinfection::ancestral-alpha-delta/4::0.852`       |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=ancestral-alpha-delta, at_weeks=40</sub>      | 0.786 UI [0.498, 0.936] fraction | pooled |                                                                   | `covid19forecasting2023lancet::protection_vs_reinfection::ancestral-alpha-delta/40::0.786`      |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=ancestral-alpha-delta, at_weeks=80</sub>      | 0.555 UI [0.188, 0.817] fraction | pooled | ⚠ scarce data beyond 40 weeks                                    | `covid19forecasting2023lancet::protection_vs_reinfection::ancestral-alpha-delta/80::0.555`      |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=omicron-BA.1, at_weeks=40</sub>               | 0.361 UI [0.244, 0.513] fraction | pooled |                                                                   | `covid19forecasting2023lancet::protection_vs_reinfection::omicron-BA.1/40::0.361`               |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=omicron-BA.1, at_weeks=pooled-all-times</sub> | 0.453 UI [0.173, 0.761] fraction | pooled | ⚠ NOT a time-zero value; pooled across all times since infection | `covid19forecasting2023lancet::protection_vs_reinfection::omicron-BA.1/pooled-all-times::0.453` |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=omicron-BA.2, at_weeks=4</sub>                | 0.854 UI [0.74, 0.911] fraction  | pooled |                                                                   | `covid19forecasting2023lancet::protection_vs_reinfection::omicron-BA.2/4::0.854`                |
| [x] | [ ] | P2  | protection_vs_reinfection<sub>variant=omicron-BA.2, at_weeks=40</sub>               | 0.37 UI [0.235, 0.422] fraction  | pooled | an independent second Omicron-era waning curve                    | `covid19forecasting2023lancet::protection_vs_reinfection::omicron-BA.2/40::0.37`                |
| [x] | [ ] | P2  | protection_vs_severe<sub>variant=ancestral-alpha-delta, at_weeks=40</sub>           | 0.902 UI [0.697, 0.975] fraction | pooled | ⚠ NOT-the-omega-curve                                            | `covid19forecasting2023lancet::protection_vs_severe::ancestral-alpha-delta/40::0.902`           |
| [x] | [ ] | P2  | protection_vs_severe<sub>variant=omicron-BA.1, at_weeks=40</sub>                    | 0.889 UI [0.847, 0.909] fraction | pooled | ⚠ NOT-the-omega-curve                                            | `covid19forecasting2023lancet::protection_vs_severe::omicron-BA.1/40::0.889`                    |
| [x] | [ ] | P2  | protection_vs_symptomatic<sub>variant=ancestral-alpha-delta, at_weeks=40</sub>      | 0.784 UI [0.561, 0.905] fraction | pooled |                                                                   | `covid19forecasting2023lancet::protection_vs_symptomatic::ancestral-alpha-delta/40::0.784`      |
| [x] | [ ] | P2  | protection_vs_symptomatic<sub>variant=omicron-BA.1, at_weeks=40</sub>               | 0.377 UI [0.228, 0.541] fraction | pooled |                                                                   | `covid19forecasting2023lancet::protection_vs_symptomatic::omicron-BA.1/40::0.377`               |

## `biggerstaff2014bmcid`

[10.1186/1471-2334-14-480](https://doi.org/10.1186/1471-2334-14-480) · `PMC4169819` · verification: full-text

*Where things live:* per-pandemic Tables 1-5 footers + Results per-pandemic sections; zoonotic Table 6

| T   | I   | Pri | Parameter                                                 | Value                               | Source            | Notes                                                          | key                                                           |
| --- | --- | --- | --------------------------------------------------------- | ----------------------------------- | ----------------- | -------------------------------------------------------------- | ------------------------------------------------------------- |
| [x] | [ ] | P1  | **R0**<sub>context=seasonal</sub>                   | 1.28 IQR [1.19, 1.37] dimensionless | literature-median | ⚠ 1.28 in Table 5, 1.27 in Results and Discussion             | `biggerstaff2014bmcid::R0::seasonal/community::1.28`        |
| [x] | [ ] | P1  | **R0**<sub>context=zoonotic-novel</sub>             | 0.34 IQR [0.05, 0.98] dimensionless | literature-median | 4 of 6 estimates <1; natural LOWER anchor for a broad R0 prior | `biggerstaff2014bmcid::R0::zoonotic-novel::0.34`            |
| [x] | [ ] | P1  | **generation_time**<sub>context=pandemic-1918</sub> | 3.3 day                             | assumed           | ⚠ ASSUMED input to the R calculations, not an estimate        | `biggerstaff2014bmcid::generation_time::pandemic-1918::3.3` |
| [x] | [ ] | P1  | **generation_time**<sub>context=seasonal</sub>      | 3.0 day                             | assumed           | ⚠ assumed-input                                               | `biggerstaff2014bmcid::generation_time::seasonal::3.0`      |
| [x] | [ ] | P2  | R0<sub>context=pandemic-1918</sub>                        | 1.8 IQR [1.47, 2.27] dimensionless  | literature-median |                                                                | `biggerstaff2014bmcid::R0::pandemic-1918/community::1.8`    |
| [x] | [ ] | P2  | R0<sub>context=pandemic-1957</sub>                        | 1.65 IQR [1.53, 1.7] dimensionless  | literature-median |                                                                | `biggerstaff2014bmcid::R0::pandemic-1957/community::1.65`   |
| [x] | [ ] | P2  | R0<sub>context=pandemic-1968</sub>                        | 1.8 IQR [1.56, 1.85] dimensionless  | literature-median |                                                                | `biggerstaff2014bmcid::R0::pandemic-1968/community::1.8`    |
| [x] | [ ] | P2  | R0<sub>context=pandemic-2009</sub>                        | 1.46 IQR [1.3, 1.7] dimensionless   | literature-median |                                                                | `biggerstaff2014bmcid::R0::pandemic-2009/community::1.46`   |
| [x] | [ ] | P2  | R0<sub>context=pandemic-1918</sub>                        | 3.82 IQR [2.68, 4.84] dimensionless | literature-median |                                                                | `biggerstaff2014bmcid::R0::pandemic-1918/confined::3.82`    |
| [x] | [ ] | P2  | R0<sub>context=pandemic-2009</sub>                        | 1.96 IQR [1.5, 2.23] dimensionless  | literature-median |                                                                | `biggerstaff2014bmcid::R0::pandemic-2009/confined::1.96`    |
| [x] | [ ] | P2  | generation_time<sub>context=pandemic-2009</sub>           | 2.8 day                             | assumed           | ⚠ assumed-input                                               | `biggerstaff2014bmcid::generation_time::pandemic-2009::2.8` |

## `dhungel2022ijerph`

[10.3390/ijerph191811613](https://doi.org/10.3390/ijerph191811613) · `PMC9517346` · verification: full-text

*Where things live:* pooled -> Results para 3 + Abstract; trim-and-fill -> Results/Discussion; recommendation -> Conclusions

| T   | I   | Pri | Parameter                                                   | Value                           | Source | Notes                                                                            | key                                                          |
| --- | --- | --- | ----------------------------------------------------------- | ------------------------------- | ------ | -------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| [x] | [ ] | P1  | **R0**<sub>analysis=trim-and-fill-bias-adjusted</sub> | 1.82 [1.74, 1.91] dimensionless | pooled | the headline estimate falls by ~30% under publication-bias correction - the sing | `dhungel2022ijerph::R0::trim-and-fill-bias-adjusted::1.82` |
| [x] | [ ] | P2  | R0                                                          | 2.66 [2.41, 2.94] dimensionless | pooled |                                                                                  | `dhungel2022ijerph::R0::2.66`                              |
| [x] | [ ] | P2  | R0<sub>analysis=exclude-studies-below-1</sub>               | 2.92 [2.7, 3.16] dimensionless  | pooled |                                                                                  | `dhungel2022ijerph::R0::exclude-studies-below-1::2.92`     |
| [x] | [ ] | P2  | R0<sub>stratum=method-exponential-growth</sub>              | 3.06 dimensionless              | pooled |                                                                                  | `dhungel2022ijerph::R0::method-exponential-growth::3.06`   |
| [x] | [ ] | P2  | R0<sub>stratum=method-compartmental</sub>                   | 2.99 dimensionless              | pooled |                                                                                  | `dhungel2022ijerph::R0::method-compartmental::2.99`        |
| [x] | [ ] | P2  | R0<sub>stratum=location-USA</sub>                           | 4.09 dimensionless              | pooled |                                                                                  | `dhungel2022ijerph::R0::location-USA::4.09`                |
| [x] | [ ] | P2  | R0<sub>stratum=location-Africa</sub>                        | 1.94 dimensionless              | pooled |                                                                                  | `dhungel2022ijerph::R0::location-Africa::1.94`             |

## `alimohamadi2020jpmph`

[10.3961/jpmph.20.076](https://doi.org/10.3961/jpmph.20.076) · `PMC7280807` · verification: full-text

*Where things live:* Results "Pooled Estimation..." + Abstract

| T   | I   | Pri | Parameter | Value                           | Source | Notes | key                                |
| --- | --- | --- | --------- | ------------------------------- | ------ | ----- | ---------------------------------- |
| [x] | [ ] | P2  | R0        | 3.32 [2.81, 3.82] dimensionless | pooled |       | `alimohamadi2020jpmph::R0::3.32` |

## `guerra2017lancetid`

[10.1016/S1473-3099(17)30307-9](https://doi.org/10.1016/S1473-3099(17)30307-9) · verification: ⚠️ **ABSTRACT ONLY**

> Full text was not retrievable. These values rest on the abstract alone —
> the highest-risk rows in the file. If you have journal access, this is
> where checking pays off most.

*Where things live:* Abstract only; stratified medians unavailable

| T   | I   | Pri | Parameter | Value                     | Source  | Notes                                                                                       | key                                                                    |
| --- | --- | --- | --------- | ------------------------- | ------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| [ ] | [ ] | P2  | R0        | (no value) dimensionless  | assumed | ⚠ the figure the authors argue against, derived from a single early England/New York study | `guerra2017lancetid::R0`                                             |
| [x] | [ ] | P2  | R0        | [1.43, 770] dimensionless | pooled  | ⚠ reported by a citing paper, not read from Guerra directly                                | `guerra2017lancetid::R0::dynamice2025pgph introduction::[1.43, 770]` |

## `dynamice2025pgph`

[10.1371/journal.pgph.0006731](https://doi.org/10.1371/journal.pgph.0006731) · `PMC13378968` · verification: full-text

*Where things live:* Results "Posterior R0 estimates" + Fig 1; period strata Results "Factors associated with R0"; priors Table 1

| T   | I   | Pri | Parameter                                              | Value                     | Source  | Notes                                                                            | key                                                                         |
| --- | --- | --- | ------------------------------------------------------ | ------------------------- | ------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **R0**<sub>stratum=survey-1991-2000</sub>        | 12.8 dimensionless        | fitted  |                                                                                  | `dynamice2025pgph::R0::survey-1991-2000::12.8`                            |
| [ ] | [ ] | P1  | **immunity_duration**<sub>pathogen=measles</sub> | lifelong n/a              | assumed | implies omega = 0 for measles                                                    | `dynamice2025pgph::immunity_duration::measles::lifelong`                  |
| [x] | [ ] | P1  | **incubation_period**<sub>pathogen=measles</sub> | 14 day                    | assumed | model assumption, not an estimate                                                | `dynamice2025pgph::incubation_period::measles::14`                        |
| [x] | [ ] | P2  | R0<sub>statistic=range</sub>                           | [0.93, 147] dimensionless | fitted  |                                                                                  | `dynamice2025pgph::R0::range::[0.93, 147]`                                |
| [x] | [ ] | P2  | R0<sub>stratum=survey-pre-1990</sub>                   | 8.99 dimensionless        | fitted  |                                                                                  | `dynamice2025pgph::R0::survey-pre-1990::8.99`                             |
| [x] | [ ] | P2  | R0<sub>stratum=survey-2001-2010</sub>                  | 4.48 dimensionless        | fitted  |                                                                                  | `dynamice2025pgph::R0::survey-2001-2010::4.48`                            |
| [x] | [ ] | P2  | R0<sub>stratum=survey-2011-2019</sub>                  | 5.17 dimensionless        | fitted  |                                                                                  | `dynamice2025pgph::R0::survey-2011-2019::5.17`                            |
| [x] | [ ] | P2  | R0<sub>stratum=children-only-surveys</sub>             | 13.2 dimensionless        | fitted  |                                                                                  | `dynamice2025pgph::R0::children-only-surveys::13.2`                       |
| [x] | [ ] | P2  | R0<sub>stratum=children-and-adults</sub>               | 5.19 dimensionless        | fitted  |                                                                                  | `dynamice2025pgph::R0::children-and-adults::5.19`                         |
| [ ] | [ ] | P2  | R0_prior<sub>pathogen=measles</sub>                    | 13.1 dimensionless        | assumed | a published precedent for hardcoding a prior distribution over a kinetic paramet | `dynamice2025pgph::R0_prior::measles/log-normal/guerra2017lancetid::13.1` |

## `boelle2011influenza`

[10.1111/j.1750-2659.2011.00234.x](https://doi.org/10.1111/j.1750-2659.2011.00234.x) · `PMC4942041` · verification: full-text

*Where things live:* SI -> Results "Serial intervals and generation times"; R0 -> Results "Reproduction numbers"; Tables 1-2

| T   | I   | Pri | Parameter                                             | Value                    | Source            | Notes                                                                                                                                                  | key                                                                                            |
| --- | --- | --- | ----------------------------------------------------- | ------------------------ | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **R0**                                          | 1.5 dimensionless        | literature-median |                                                                                                                                                        | `boelle2011influenza::R0::['under-reporting-accounted', 'generation-time-near-3-days']::1.5` |
| [x] | [ ] | P1  | **serial_interval**                             | 3.0 [2.4, 3.6] day       | pooled            |                                                                                                                                                        | `boelle2011influenza::serial_interval::household-contact::3.0`                               |
| [x] | [ ] | P1  | **serial_interval**                             | 2.6 day                  | pooled            | adjusted for tertiary transmission                                                                                                                     | `boelle2011influenza::serial_interval::2.6`                                                  |
| [x] | [ ] | P2  | R0                                                    | 1.6 dimensionless        | literature-median | ⚠ an earlier version recorded 1.2-3.1 from the abstract; Results gives 1.1-3.1 with median 1.6. Netherlands estimate was 0.5, below the stated bound  | `boelle2011influenza::R0::community::1.6`                                                    |
| [x] | [ ] | P2  | R0<sub>context=pandemic-1889</sub>                    | 2.1 dimensionless        | literature-median | across 96 cities, GT 2.8 d                                                                                                                             | `boelle2011influenza::R0::pandemic-1889::2.1`                                                |
| [x] | [ ] | P2  | R0<sub>context=pandemic-1918</sub>                    | [1.3, 2.5] dimensionless | literature-median | GT approx 3 d; SYSTEMATICALLY LOWER than biggerstaff2014's 1.80 median for the s                                                                       | `boelle2011influenza::R0::pandemic-1918::[1.3, 2.5]`                                         |
| [ ] | [ ] | P2  | serial_interval                                       | [1.9, 4.4] day           | pooled            | ⚠ an earlier version recorded an upper bound of 6.0; that figure is the REVIEWERS' OWN CORRECTION for a Canadian SEIR study, not a published estimate | `boelle2011influenza::serial_interval::model-based::[1.9, 4.4]`                              |
| [x] | [ ] | P2  | serial_interval<sub>pathogen=seasonal-influenza</sub> | [2.6, 3.6] day           | pooled            | the pre-2009 household evidence the authors treat as best prior                                                                                        | `boelle2011influenza::serial_interval::seasonal-influenza::[2.6, 3.6]`                       |

## `zhuang2020ijid`

[10.1016/j.ijid.2020.04.044](https://doi.org/10.1016/j.ijid.2020.04.044) · `PMC7194543` · verification: full-text

*Where things live:* Methods paras 2-3 (model); The Study (R0 values)

| T   | I   | Pri | Parameter                                   | Value                        | Source  | Notes                                                                            | key                                                             |
| --- | --- | --- | ------------------------------------------- | ---------------------------- | ------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| [x] | [ ] | P1  | **R0**<sub>location=South-Korea</sub> | 2.6 [2.3, 2.9] dimensionless | fitted  |                                                                                  | `zhuang2020ijid::R0::South-Korea/growth from 2020-01-31::2.6` |
| [x] | [ ] | P1  | **R0**<sub>location=Italy</sub>       | 2.6 [2.3, 2.9] dimensionless | fitted  |                                                                                  | `zhuang2020ijid::R0::Italy/growth from 2020-02-05::2.6`       |
| [x] | [ ] | P1  | **R0**<sub>location=Italy</sub>       | 3.3 [3.0, 3.6] dimensionless | fitted  |                                                                                  | `zhuang2020ijid::R0::Italy/growth from 2020-02-10::3.3`       |
| [x] | [ ] | P2  | R0<sub>location=South-Korea</sub>           | 3.2 [2.9, 3.5] dimensionless | fitted  |                                                                                  | `zhuang2020ijid::R0::South-Korea/growth from 2020-02-05::3.2` |
| [x] | [ ] | P2  | serial_interval                             | SD 3.1 day                   | assumed | assumed from prior literature; this is what converts growth rate into R0 and dri | `zhuang2020ijid::serial_interval::gamma`                      |

## `marziano2023eid`

[10.3201/eid2907.221718](https://doi.org/10.3201/eid2907.221718) · `PMC10310358` · verification: full-text

*Where things live:* The Study paras 2 (SI), 4 (R0), 5 (district Rt); Figs 1D-F, 2B

| T   | I   | Pri | Parameter                                              | Value                          | Source  | Notes                                                          | key                                                                    |
| --- | --- | --- | ------------------------------------------------------ | ------------------------------ | ------- | -------------------------------------------------------------- | ---------------------------------------------------------------------- |
| [x] | [ ] | P1  | **serial_interval**<sub>outbreak=2022</sub>      | 11.7 [8.2, 15.8] day           | fitted  |                                                                | `marziano2023eid::serial_interval::2022/Weibull::11.7`               |
| [x] | [ ] | P1  | **serial_interval**<sub>outbreak=2000-2001</sub> | 12.0 [10.0, 14.2] day          | fitted  | larger sample than the 2022 estimate; independent confirmation | `marziano2023eid::serial_interval::2000-2001/Weibull::12.0`          |
| [x] | [ ] | P2  | R0<sub>location=Mubende</sub>                          | 2.7 [1.9, 3.5] dimensionless   | fitted  |                                                                | `marziano2023eid::R0::Mubende/2000-2001 serial interval::2.7`        |
| [x] | [ ] | P2  | R0<sub>location=Mubende</sub>                          | 2.4 [1.7, 3.3] dimensionless   | fitted  |                                                                | `marziano2023eid::R0::Mubende/2022 serial interval::2.4`             |
| [x] | [ ] | P2  | R0<sub>pathogen=Sudan-ebolavirus</sub>                 | [1.3, 4.1] dimensionless       | assumed |                                                                | `marziano2023eid::R0::Sudan-ebolavirus/prior-literature::[1.3, 4.1]` |
| [x] | [ ] | P2  | Rt<sub>location=Kassanda, statistic=peak</sub>         | 3.5 [2.5, 4.9] dimensionless   | fitted  |                                                                | `marziano2023eid::Rt::Kassanda/peak::3.5`                            |
| [x] | [ ] | P2  | Rt<sub>location=Mubende, statistic=trough</sub>        | 0.71 [0.5, 0.91] dimensionless | fitted  |                                                                | `marziano2023eid::Rt::Mubende/trough::0.71`                          |

## `chan2024medrxiv`

[10.1101/2024.08.17.24312064](https://doi.org/10.1101/2024.08.17.24312064) · `PMC11370535` · verification: full-text

*Where things live:* Results "The household data"; "Sensitivity of other transmission parameters to the incubation period"

| T   | I   | Pri | Parameter                                                                            | Value                     | Source  | Notes                                                                            | key                                                                          |
| --- | --- | --- | ------------------------------------------------------------------------------------ | ------------------------- | ------- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=symptomatic, scenario=short-incubation</sub> | 2.6 [2.3, 3.0] day        | fitted  |                                                                                  | `chan2024medrxiv::infectious_period::symptomatic/short-incubation::2.6`    |
| [x] | [ ] | P1  | **infectious_period**<sub>stratum=symptomatic, scenario=long-incubation</sub>  | 1.2 [0.7, 1.9] day        | fitted  |                                                                                  | `chan2024medrxiv::infectious_period::symptomatic/long-incubation::1.2`     |
| [x] | [ ] | P1  | **latent_period**<sub>scenario=short-incubation</sub>                          | 0.4 [0.2, 0.6] day        | fitted  |                                                                                  | `chan2024medrxiv::latent_period::short-incubation::0.4`                    |
| [x] | [ ] | P1  | **latent_period**<sub>scenario=long-incubation</sub>                           | 0.9 [0.2, 1.6] day        | fitted  |                                                                                  | `chan2024medrxiv::latent_period::long-incubation::0.9`                     |
| [x] | [ ] | P1  | **presymptomatic_infectious_period**<sub>scenario=short-incubation</sub>       | 0.2 [0.0, 0.4] day        | fitted  |                                                                                  | `chan2024medrxiv::presymptomatic_infectious_period::short-incubation::0.2` |
| [x] | [ ] | P1  | **presymptomatic_infectious_period**<sub>scenario=long-incubation</sub>        | 3.4 [2.7, 4.1] day        | fitted  |                                                                                  | `chan2024medrxiv::presymptomatic_infectious_period::long-incubation::3.4`  |
| [x] | [ ] | P1  | **relative_infectiousness_asymptomatic**                                       | 0.57 ratio                | assumed | an ASSUMPTION in this paper, but an independent modelling choice for the same qu | `chan2024medrxiv::relative_infectiousness_asymptomatic::0.57`              |
| [x] | [ ] | P2  | generation_time_intrinsic                                                            | 3.2 [2.9, 3.6] day        | fitted  |                                                                                  | `chan2024medrxiv::generation_time_intrinsic::3.2`                          |
| [x] | [ ] | P2  | generation_time_realized                                                             | 2.8 [2.7, 3.0] day        | fitted  |                                                                                  | `chan2024medrxiv::generation_time_realized::2.8`                           |
| [x] | [ ] | P2  | incubation_period                                                                    | SD 0.66 day               | assumed |                                                                                  | `chan2024medrxiv::incubation_period::gamma/lessler2009lancetid`            |
| [x] | [ ] | P2  | presymptomatic_transmission_fraction                                                 | [0.03, 0.76] fraction     | fitted  |                                                                                  | `chan2024medrxiv::presymptomatic_transmission_fraction::[0.03, 0.76]`      |
| [x] | [ ] | P2  | serial_interval_intrinsic                                                            | 3.2 [2.8, 3.5] SD 2.2 day | fitted  |                                                                                  | `chan2024medrxiv::serial_interval_intrinsic::3.2`                          |

## `levy2013aje`

[10.1093/aje/kws402](https://doi.org/10.1093/aje/kws402) · `PMC3676150` · verification: ⚠️ **ABSTRACT ONLY**

> Full text was not retrievable. These values rest on the abstract alone —
> the highest-risk rows in the file. If you have journal access, this is
> where checking pays off most.

*Where things live:* Abstract only

| T   | I   | Pri | Parameter                                     | Value   | Source | Notes                                                                            | key                                                |
| --- | --- | --- | --------------------------------------------- | ------- | ------ | -------------------------------------------------------------------------------- | -------------------------------------------------- |
| [x] | [ ] | P3  | serial_interval<sub>subtype=all</sub>         | 3.3 day | fitted | ⚠ pediatric-index-cases                                                         | `levy2013aje::serial_interval::all::3.3`         |
| [x] | [ ] | P3  | serial_interval<sub>subtype=A-H1N1pdm09</sub> | 3.1 day | fitted |                                                                                  | `levy2013aje::serial_interval::A-H1N1pdm09::3.1` |
| [x] | [ ] | P3  | serial_interval<sub>subtype=B</sub>           | 3.7 day | fitted | 22% longer than pdm09, 95% CI [4%, 43%] - the CI is on the percentage difference | `levy2013aje::serial_interval::B::3.7`           |

## `petrie2013plosone`

[10.1371/journal.pone.0075339](https://doi.org/10.1371/journal.pone.0075339) · `PMC3783407` · verification: full-text

*Where things live:* Table 4 (serial intervals); Table 3 (SIR); Results

| T   | I   | Pri | Parameter                                 | Value              | Source | Notes                                                       | key                                                                        |
| --- | --- | --- | ----------------------------------------- | ------------------ | ------ | ----------------------------------------------------------- | -------------------------------------------------------------------------- |
| [x] | [ ] | P1  | **illness_duration**                | 8 day              | fitted | ⚠ NOT an infectious period; right-censored, 52% unresolved | `petrie2013plosone::illness_duration::8`                                 |
| [ ] | [ ] | P2  | secondary_infection_risk                  | 0.097 fraction     | fitted | ⚠ underestimate-symptomatic-testing-only                   | `petrie2013plosone::secondary_infection_risk::0.097`                     |
| [x] | [ ] | P2  | serial_interval<sub>subtype=all</sub>     | 3.2 [2.4, 3.9] day | fitted |                                                             | `petrie2013plosone::serial_interval::all/bootstrap, 1000 resamples::3.2` |
| [x] | [ ] | P2  | serial_interval<sub>subtype=A-H3N2</sub>  | 2.5 [1.8, 3.3] day | fitted |                                                             | `petrie2013plosone::serial_interval::A-H3N2::2.5`                        |
| [x] | [ ] | P2  | serial_interval<sub>subtype=A-pH1N1</sub> | 2.8 [1.3, 5.0] day | fitted |                                                             | `petrie2013plosone::serial_interval::A-pH1N1::2.8`                       |
| [x] | [ ] | P2  | serial_interval<sub>subtype=B</sub>       | 4.9 [3.3, 6.3] day | fitted | p=.02 vs influenza A                                        | `petrie2013plosone::serial_interval::B::4.9`                             |

## `rai2020cegh`

[10.1016/j.cegh.2020.08.007](https://doi.org/10.1016/j.cegh.2020.08.007) · `PMC7448781` · verification: full-text

*Where things live:* Abstract + Results summary-statistics table, forest plot

| T   | I   | Pri | Parameter                                      | Value                 | Source  | Notes                               | key                                                    |
| --- | --- | --- | ---------------------------------------------- | --------------------- | ------- | ----------------------------------- | ------------------------------------------------------ |
| [x] | [ ] | P3  | serial_interval<sub>model=random-effects</sub> | 5.19 [4.37, 6.02] day | pooled  |                                     | `rai2020cegh::serial_interval::random-effects::5.19` |
| [x] | [ ] | P3  | serial_interval<sub>model=fixed-effects</sub>  | 5.4 [5.19, 5.61] day  | pooled  | ⚠ CI spuriously narrow at I2=89.9% | `rai2020cegh::serial_interval::fixed-effects::5.4`   |
| [x] | [ ] | P3  | serial_interval<sub>pathogen=influenza</sub>   | 3.6 [2.9, 4.3] day    | assumed | comparator cited in Discussion      | `rai2020cegh::serial_interval::influenza::3.6`       |
| [x] | [ ] | P3  | serial_interval<sub>pathogen=MERS-CoV</sub>    | 7.6 [2.5, 23.1] day   | assumed | comparator cited in Discussion      | `rai2020cegh::serial_interval::MERS-CoV::7.6`        |
| [x] | [ ] | P3  | serial_interval<sub>pathogen=SARS-CoV</sub>    | 8.4 SD 3.8 day        | assumed | comparator cited in Discussion      | `rai2020cegh::serial_interval::SARS-CoV::8.4`        |
| [x] | [ ] | P3  | serial_interval<sub>pathogen=measles</sub>     | 11.7 day              | assumed | comparator cited in Discussion      | `rai2020cegh::serial_interval::measles::11.7`        |
