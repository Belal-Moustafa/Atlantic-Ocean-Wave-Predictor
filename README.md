# Atlantic-Ocean-Wave-Predictor

Machine-learning downscaling of CMIP6 climate scenarios into a future North Atlantic wave climate, for ship structural design.

Two XGBoost models predict the **daily maximum significant wave height (Hs)** at 13 waypoints on four North Atlantic shipping routes, from wind, pressure and sea-surface temperature only. They are trained on ERA5 (1979-2024) and then driven by the CMIP6 scenarios **SSP2-4.5** and **SSP5-8.5** for **2026-2055**.

This repository is the short, readable version of a 44-step research notebook. It keeps the same data rules, the same features, the same split and the same 10 trained models, so **every number below is reproduced exactly**.

---

## Overview

| Item | Value |
|---|---|
| Target | `hs_max` = maximum of the 24 hourly ERA5 Hs values of a day |
| Inputs | daily means of `u10`, `v10`, `msl`, `sst` (CMIP6: `uas`, `vas`, `psl`, `tos`) + position + season |
| Waypoints | 13 on 4 routes: Lisbon-New York, Lisbon-Hamburg, New York-Rotterdam, Halifax-Liverpool |
| Period | ERA5 1979-2024 (16,802 days x 13 = 218,426 daily rows) |
| Features | 60 |
| Models | **First model** (XGBoost, squared error) and **tau model** (XGBoost, quantile loss at tau = 0.80); each is 5 seeds averaged |
| Climate model | CMIP6 `MPI-ESM1-2-LR`, member `r10i1p1f1`; historical 1979-2014, SSP2-4.5 and SSP5-8.5 2026-2055 |

## Project Objective

Ships are designed for the sea states of the past. The question is whether the waves a ship meets on the North Atlantic during its service life (2026-2055) will be different. CMIP6 climate models give future wind and pressure but **no waves**, so a model is trained to turn the atmosphere into waves, and is then run on the future atmosphere.

**The governing rule:** the target may use the hourly record (the daily maximum), but every input must be a **daily mean**, because a CMIP6 daily file contains nothing else. A model that used, say, the daily maximum wind could not be run on a climate scenario at all.

---

## Workflow

| Notebook | What it does |
|---|---|
| [`0_Download_Data`](notebooks/0_Download_Data.ipynb) | Downloads ERA5 (Copernicus CDS) and CMIP6 (Pangeo, Google Cloud). Skips files that already exist. |
| [`1_Data_Preparation`](notebooks/1_Data_Preparation.ipynb) | Reads the hourly ERA5 files with checks, makes the daily table, builds the 60 features, splits by years |
| [`2_First_Model`](notebooks/2_First_Model.ipynb) | Baselines, the first model, scores on the test years (all days, top 5%, top 2%) |
| [`3_Tau_Model`](notebooks/3_Tau_Model.ipynb) | The tau = 0.80 model, comparison with the first model, MAE by wave-height class |
| [`4_Future_Projection`](notebooks/4_Future_Projection.ipynb) | CMIP6 bias correction (QDM), future waves + MAE, strongest wave, storms per year, the Excel file |

### 1. Data preparation
1. **Read** each waypoint's ERA5 file. Each file holds a wave part (0.5 deg grid) and a wind/pressure/SST part (0.25 deg grid). Checks: parts recognised by content, same hours, each on its own grid near the requested point, every variable inside its physical range (catches unit mistakes). Values are read as float64.
2. **Hourly to daily.** Target = daily **max** of Hs. Inputs = daily **means**. Wind speed is taken from the mean wind **vector**, the only wind speed CMIP6 can give. Pressure Pa to hPa, SST K to degC. A day with fewer than 20 valid hours becomes NaN.
3. **60 features**, all looking backward only and computed one waypoint at a time:

   | Group | n | Features |
   |---|---|---|
   | Base | 15 | `u`, `v`, `spd`, `spd2`, `dir_sin`, `dir_cos`, `psl`, `temp`, `temp_anom`, `lat`, `lon`, `doy_sin`, `doy_cos`, `doy_sin2`, `doy_cos2` |
   | Lags | 20 | `spd`, `spd2`, `psl`, `u`, `v` at 1, 2, 3, 5 days |
   | Rolling (window ends today) | 22 | `spd` mean/max/std and `psl` mean/min over 2, 3, 5, 10 days; `spd2` sums over 3 and 5 days |
   | Changes | 3 | `psl_d1`, `psl_d2`, `spd_d1` |

   `temp_anom` uses an SST climatology of the **training years only**, saved and reused for CMIP6. The first 9 days of each waypoint (no full history) are dropped: 218,309 rows remain.
4. **Split by years, never at random** (a random split puts one storm in both sets). The 9 days after each boundary are removed.

   | Split | Years | Rows | Use |
   |---|---|---|---|
   | Train | 1979-2010 | 151,710 | fit |
   | Validation | 2011-2017 | 33,124 | early stopping and every choice |
   | Test | 2018-2024 | 33,124 | report only |

### 2-3. The models
* Settings: `max_depth` 8, `eta` 0.03, `subsample` 0.8, `colsample_bytree` 0.8, `min_child_weight` 20, `reg_lambda` 1, `hist`; up to 4,000 trees with early stopping on validation (patience 100).
* Each model is **5 seeds (18-22) averaged**. The 10 boosters are in [`models/`](models). The notebooks **load** them; `RETRAIN = True` in notebook 2 trains them again (a re-train can differ in the 4th decimal because CPU thread order changes floating-point sums).
* **Top 5% / Top 2%** are the test days whose **true** Hs is in the highest 5% / 2%.

### 4. The future
1. **Bias correction:** quantile delta mapping (Cannon et al., 2015), per variable, waypoint and month (624 corrections), fitted on 1979-2014. It removes CMIP6's bias and keeps its projected change.
2. Same feature function and the same saved SST climatology, then both models.
3. For each day, the **worst wave over the 13 waypoints** (a ship meets the worst sea on its route).
4. **+ MAE:** each predicted wave gets the test-period MAE of its wave-height class.
5. **Storms:** days above one fixed bar (historical 99th percentile of tau model + MAE); days at most 3 days apart are one storm.

---

## Results

### Test years 2018-2024 (33,124 waypoint-days)

| Model | All days MAE (m) | Top 5% MAE (m) | Top 2% MAE (m) | Top 2% bias (m) |
|---|---|---|---|---|
| **First model** | **0.4435** | 1.1258 | 1.4014 | -1.1191 |
| **Tau model** | 0.5759 | **0.9977** | **1.1639** | -0.4557 |
| Linear (OLS), best usable baseline | 0.6565 | 1.3994 | 1.7457 | -1.5850 |
| Climatology | 0.9075 | 3.1033 | 4.2345 | -4.2345 |

Top 5% = true Hs >= 6.395 m (1,657 days); Top 2% = true Hs >= 7.747 m (663 days). The first model is best on ordinary days; the tau model is better on the storm days. Share of days under the tau model: 0.7746 (asked for 0.80).

### MAE by wave-height class (worst wave on the route each day, test years, 2,548 days)

| Class | 0-2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-7 | 7-8 | 8-9 | 9-10 | 10-11 | 11-12 | 12+ m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| First model | 0.30 | 0.29 | 0.39 | 0.58 | 0.61 | 0.75 | 0.92 | 1.01 | 1.47 | 1.69 | 1.68 | **2.17** |
| Tau model | 0.56 | 0.52 | 0.57 | 0.74 | 0.79 | 0.82 | 0.92 | 0.95 | 1.29 | 1.25 | 1.28 | **1.56** |

### Strongest wave, 2026-2055 (prediction + MAE)

| Scenario | First model | Tau model |
|---|---|---|
| SSP2-4.5 | 13.56 + 2.17 = **15.73 m** | 13.82 + 1.56 = **15.38 m** |
| SSP5-8.5 | 13.54 + 2.17 = **15.71 m** | 13.95 + 1.56 = **15.50 m** |

### Storms per year (tau model + MAE above 13.122 m)

| Run | Storms | Per year |
|---|---|---|
| Historical 1979-2014 | 95 | 2.64 |
| SSP2-4.5 2026-2055 | 93 | 3.10 |
| SSP5-8.5 2026-2055 | 61 | 2.04 |

### Outputs
* [`outputs/wave_heights_2026_2055.xlsx`](outputs/wave_heights_2026_2055.xlsx): one sheet for SSP2-4.5 and one for SSP5-8.5, one row per day (10,948 days each): Hs, MAE and Hs + MAE for both models.
* `outputs/*.csv`: the tables above. `outputs/figures/`: the figures.

---

## Repository Structure

```
Atlantic-Ocean-Wave-Predictor/
├── notebooks/            0-4, run in order (build_notebooks.py regenerates them)
├── models/               the 10 trained XGBoost models (5 seeds x 2 models)
├── outputs/              Excel file, result tables, figures
├── config.py             every shared setting (waypoints, years, paths, model settings)
├── wave_pipeline.py      the functions the notebooks call
├── requirements.txt
└── data/                 NOT in the repository (see below)
    ├── era5_raw/         13 ERA5 files, era5ts_<route>_<waypoint>.nc
    ├── cmip6/            cmip6_historical.csv, cmip6_ssp245.csv, cmip6_ssp585.csv
    └── work/             tables written by notebook 1
```

## Running it

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook          # run 0, 1, 2, 3, 4 in order
```

**Data.** The data is not stored here (about 300 MB). Notebook 0 downloads it:
* **ERA5** needs a free [Copernicus CDS](https://cds.climate.copernicus.eu) account: accept the licence of `reanalysis-era5-single-levels-timeseries` and put your API key in `~/.cdsapirc`. Never commit the key. The CDS queue can take from minutes to hours.
* **CMIP6** needs nothing: it is read anonymously from the public Pangeo mirror on Google Cloud.

If you already have the files, put them in `data/era5_raw/` and `data/cmip6/` with the names above and start from notebook 1.

---

## Engineering Notes and Limits

* The model learns ERA5's wave model, not buoy measurements.
* No wave variable is an input (CMIP6 has none): the sea state comes from wind, pressure and SST only.
* One climate model and one member: the spread between climate models is not covered.
* On the biggest seas both models predict too low; the MAE by class is added for that reason. It corrects the average error of each class, not the error of a given day.
* CMIP6 storms do not fall on real calendar days: a date in the Excel file is a model day, not a forecast for that day.
* The SSP2-4.5 vs SSP5-8.5 difference is a result of this chain (one model, one member), not a physical finding.

## Authors

Youssef Elsaka, Belal Moustafa, Youssef Elghetany. Supervisor: Prof. Heba S. El-Kilani.
