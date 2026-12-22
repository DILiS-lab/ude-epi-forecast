# Metadata on datasets

## phase0
- simulated synthetic data
- based on simulated curves with simbaML and postprocessing of simulated prediction maps

### diph_ww_irregular_20002010.csv
- simulated on SEIR
- modality: wastewaster (LOD = 1 500)
- time frequency: irregular, four samples in a week
- population: 20 002 010

### ebola_cases_daily_17501710.csv
- simulated on SEIR
- modality: new cases
- time frequency: daily
- population: 17 501 710

### ebola_cases_monthly_17501710.csv
- simulated on SEIR
- modality: new cases
- time frequency: monthly
- population: 17 501 710

### influenza_inpatients_weekly_60000000.csv
- simulated on SEIRS
- modality: inpatients
- time frequency: weekly
- population: 60 000 000

### influenza_ww_regular_60000000.csv
- simulated on SEIRS
- modality: wastewater (LOD = 5 000 000)
- time frequency: weekly on Mo and We
- population: 60 000 000

### rubella_cons_7dAvg_300015.csv
- simulated on SEIR
- modality: averaged consultation rates per 100 000
- time frequency: weekly
- population 300 015

### scarlet_cases_weekly_6000000.csv
- simulated on SIR
- modality: cases
- time frequency: weekly
- population: 6 000 000

### varicella_occupancy_7dAvg_400049.csv
- simulated on SEIR
- modality: averaged bed occupancy
- time frequency: weekly
- population: 400 049

## covid


### small_covid_data.csv

- source: Robert Koch-Institut case data (same source as rki_covid below), given to us by Umur;
  older download, exact version unknown
- grouped by `Refdatum`: symptom onset date where known, else reporting date
  (checked 26.11.2026: a fresh RKI download grouped by `Refdatum` matches day by day,
  correlation 1.000, ~3 cases apart on average from later RKI corrections)
- time window: 2020-02-20 to 2020-05-29 (100 days); `day_idx` holds the date
- the `Refdatum` curve peaks about a week before the `Meldedatum` one (16 Mar vs early Apr);
  for counts by reporting date use rki_covid/rki_germany_daily_cases.csv

## rki_covid

### rki_germany_daily_cases.csv

- raw data: Aktuell_Deutschland_SarsCov2_Infektionen.csv (one row per case group: district, age group, sex, reporting date, onset date)
- source: Robert Koch-Institut, "SARS-CoV-2-Infektionen in Deutschland", [GitHub](https://github.com/robert-koch-institut/SARS-CoV-2-Infektionen_in_Deutschland) (each version archived on Zenodo with a DOI)
- "Creative Commons Attribution 4.0 International" (CC BY 4.0): credit the Robert Koch-Institut
- download: 25.11.2026, raw file sha256 `12a62cb2bcd5347c1154c9c906542e65b338795baf62ecce1725a4983bcad515`
- unit: reported cases per day, all of Germany
- time frequency: daily, every day (weekends lower: reported counts, not removed)
- time window: 2020-01-02 to 2026-11-24 (2,519 days)
- columns: `date`, `date_diff` (days since 2020-01-02), `weekday`, `new_cases`
- zero days: 34 in early 2020 (before the epidemic), 22 in 2026 (mostly weekends with no reports)
- built as: `new_cases` = sum of `AnzahlFall` over all districts, ages and sexes with `NeuerFall` in (0, 1) (the RKI's rule for the current count; -1 rows are corrections), per `Meldedatum`; days without cases filled with 0:

  ```python
  df = pd.read_csv(raw, usecols=["Meldedatum", "NeuerFall", "AnzahlFall"])
  cases = df[df.NeuerFall.isin([0, 1])].groupby("Meldedatum")["AnzahlFall"].sum()
  cases.index = pd.to_datetime(cases.index)
  days = pd.date_range(cases.index.min(), cases.index.max(), freq="D")
  daily = cases.reindex(days, fill_value=0).astype(int)
  ```
- configs: `covid_de_rki_wave1_daily` (window 2020-02-20 to 2020-05-29)

## simbaml_synthetic

made with SimbaML

https://github.com/DILiS-lab/SimbaML

## wastewater

### wastewater_covid19_glasgow.csv

- raw data: wastewater_covid19_by_la_20260826.csv
- source: [opendata.nhs.scot](https://www.opendata.nhs.scot/dataset/viral-respiratory-diseases-including-influenza-and-covid-19-data-in-scotland/resource/c2664d58-7d10-4733-83ba-1fd66ea520d9)
- "UK Open Government Licence (OGL)"
- download: 31.08.2026
- unit: weekly averaged viral RNA in million gene copies per person per day (Mgc/p/d)
- coverage: mostly 98 percent (94, 75, 64, 63 each once)
- time frequency: weekly
- time window: Feb 24 - Jan 25
- local authority: glasgow city

### wastewater_infA_fulton.csv

- raw data: CDC_Wastwater_Data_for_Influenza_A_20261020.csv
- source: WastewaterSCAN [Data.CDC.gov](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-Influenza-A/ymmh-divb/about_data)
- "Data asset is publicly available to all without restrictions (public)"
- export filters: [link](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-Influenza-A/ymmh-divb/explore/query/SELECT%0A%20%20%60record_id%60%2C%0A%20%20%60site%60%2C%0A%20%20%60state_territory%60%2C%0A%20%20%60source%60%2C%0A%20%20%60county_fips%60%2C%0A%20%20%60counties_served%60%2C%0A%20%20%60population_served%60%2C%0A%20%20%60sample_id%60%2C%0A%20%20%60sample_collect_date%60%2C%0A%20%20%60sample_type%60%2C%0A%20%20%60sample_matrix%60%2C%0A%20%20%60sample_location%60%2C%0A%20%20%60flow_rate%60%2C%0A%20%20%60concentration_method%60%2C%0A%20%20%60pasteurized%60%2C%0A%20%20%60pcr_type%60%2C%0A%20%20%60extraction_method%60%2C%0A%20%20%60major_lab_method%60%2C%0A%20%20%60inhibition_detect%60%2C%0A%20%20%60inhibition_adjust%60%2C%0A%20%20%60ntc_amplify%60%2C%0A%20%20%60pcr_target%60%2C%0A%20%20%60pcr_gene_target_agg%60%2C%0A%20%20%60pcr_target_avg_conc%60%2C%0A%20%20%60pcr_target_units%60%2C%0A%20%20%60lod_sewage%60%2C%0A%20%20%60pcr_target_detect%60%2C%0A%20%20%60pcr_target_avg_conc_lin%60%2C%0A%20%20%60pcr_target_flowpop_lin%60%2C%0A%20%20%60pcr_target_mic_lin%60%2C%0A%20%20%60hum_frac_target_mic%60%2C%0A%20%20%60hum_frac_mic_conc%60%2C%0A%20%20%60hum_frac_mic_unit%60%2C%0A%20%20%60rec_eff_percent%60%2C%0A%20%20%60rec_eff_target_name%60%2C%0A%20%20%60rec_eff_spike_matrix%60%2C%0A%20%20%60rec_eff_spike_conc%60%2C%0A%20%20%60date_updated%60%0AWHERE%0A%20%20%28%60counties_served%60%20%3D%20%22Fulton%22%29%0A%20%20AND%20%60sample_collect_date%60%20BETWEEN%20%222022-09-01%22%20AND%20%222023-02-01%22%0A%20%20AND%20caseless_one_of%28%60site%60%2C%20%22338%22%29%0AORDER%20BY%20%60sample_collect_date%60%20ASC%20NULL%20LAST/page/filter)
- download: 20.10.2026
- unit:  copies/g dry sludge
- population: 190 000
- time frequency: weekly (Mo, Tu, Wed)
- time window: Sep 22 - Feb 23
- county: Fulton (site 338)