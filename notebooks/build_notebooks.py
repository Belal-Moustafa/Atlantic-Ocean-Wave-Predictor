"""Writes the five notebooks from the cell texts below (kept as a script so the
notebooks are easy to regenerate). Run:  python build_notebooks.py"""
import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUP = '''# --- setup: make the repository root importable -----------------------------
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))     # notebooks/ -> repository root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
import wave_pipeline as wp
pd.set_option("display.width", 140)'''


def nb(cells, name):
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("MD:") else
                  nbf.v4.new_code_cell(c) for c in cells]
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                   "language": "python"}
    nbf.write(book, HERE / name)


# =============================================================================
# 0  DOWNLOAD
# =============================================================================
nb([
"""MD:# 0 - Download the data

Two sources, both free:

| Data | Source | What we take | Needs |
|---|---|---|---|
| **ERA5** (1979-2024, hourly) | Copernicus CDS, dataset `reanalysis-era5-single-levels-timeseries` | waves (`swh`, `mwp`, `mwd`) + wind, pressure, SST (`u10`, `v10`, `msl`, `sst`) at each of the 13 waypoints | a free CDS account and API key |
| **CMIP6** (daily) | Pangeo CMIP6 mirror on Google Cloud | `uas`, `vas`, `psl` (daily) and `tos` (monthly, put on the daily calendar) from `MPI-ESM1-2-LR`, member `r10i1p1f1` | nothing |

Every file that already exists is **skipped**, so this notebook can be re-run safely.
If you already have the data, skip this notebook and put the files in `data/` (see the README).""",
SETUP,
"""# =============================================================================
# 0.1  ERA5 - one hourly time series per waypoint
# =============================================================================
# Before the first run:
#   1. make a free account on https://cds.climate.copernicus.eu
#   2. accept the licence of 'reanalysis-era5-single-levels-timeseries'
#   3. put your key in  ~/.cdsapirc  (url: https://cds.climate.copernicus.eu/api
#      and key: <your key>)   - never put the key in this repository
# Downloads go through a queue on the CDS side; 13 points take from minutes to hours.
ERA5_VARIABLES = [
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "mean_sea_level_pressure", "sea_surface_temperature",
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_period", "mean_wave_direction",
]

def download_era5():
    client = None
    for w in C.WAYPOINTS:
        out = wp.era5_file(w)
        if out.exists():
            print(f"  exists   {out.name}")
            continue
        if client is None:                    # only needed if something is missing
            import cdsapi
            client = cdsapi.Client()
        print(f"  request  {w['wp_key']}  ({w['lat']}, {w['lon']})")
        client.retrieve("reanalysis-era5-single-levels-timeseries", {
            "variable": ERA5_VARIABLES,
            "location": {"longitude": float(w["lon"]), "latitude": float(w["lat"])},
            "date": [f"{C.ERA5_START}/{C.ERA5_END}"],
            "data_format": "netcdf",
        }, str(out))

download_era5()""",
"""# =============================================================================
# 0.2  CMIP6 wind and pressure (daily, atmosphere grid)
# =============================================================================
# Nearest grid cell to each waypoint. historical = 1979-2014 (overlaps ERA5, used
# for the bias correction); ssp245 / ssp585 = 2026-2055 (the ship's service life).
import gcsfs, xarray as xr

WINDOWS = {"historical": ("CMIP", "1979-01-01", "2014-12-31"),
           "ssp245": ("ScenarioMIP", "2026-01-01", "2055-12-31"),
           "ssp585": ("ScenarioMIP", "2026-01-01", "2055-12-31")}
fs = gcsfs.GCSFileSystem(token="anon")
WPS = pd.DataFrame(C.WAYPOINTS)

def atmosphere_table(exp):
    activity, t0, t1 = WINDOWS[exp]
    lons = xr.DataArray(WPS["lon"].to_numpy() % 360, dims="pt")
    lats = xr.DataArray(WPS["lat"].to_numpy(), dims="pt")
    cols, tt = {}, None
    for var in ("uas", "vas", "psl"):
        url = (f"gs://cmip6/CMIP6/{activity}/MPI-M/{C.CMIP6_MODEL}/{exp}/"
               f"{C.CMIP6_MEMBER}/day/{var}/gn/v20190710/")
        ds = xr.open_zarr(fs.get_mapper(url), consolidated=True)
        da = ds[var].sel(time=slice(t0, t1)).sel(lat=lats, lon=lons, method="nearest")
        cols[var] = da.values                       # (days, waypoints)
        tt = da["time"]
        ds.close()
    frames = []
    for i, w in WPS.iterrows():
        frames.append(pd.DataFrame({
            "year": tt.dt.year.values, "doy": tt.dt.dayofyear.values,
            "route": w["route"], "waypoint": w["waypoint"],
            "lon": w["lon"], "lat": w["lat"],
            "uas": cols["uas"][:, i], "vas": cols["vas"][:, i], "psl": cols["psl"][:, i]}))
    return pd.concat(frames, ignore_index=True)""",
"""# =============================================================================
# 0.3  CMIP6 sea-surface temperature (tos) - ocean grid, monthly
# =============================================================================
# The ocean grid is curvilinear (2-D lat/lon), so the nearest OCEAN cell is found
# with a KD-tree on the sphere. Monthly values are interpolated onto the days.
# tos is stored in degC; it is converted to K here so all three csv files have
# the same units as before (notebook 4 converts K -> degC and Pa -> hPa).
from scipy.spatial import cKDTree

def unit_sphere(lat, lon):
    lat, lon = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)

CATALOG = None

def add_tos(table, exp):
    global CATALOG
    if CATALOG is None:                       # the Pangeo list of CMIP6 stores
        CATALOG = pd.read_csv("https://storage.googleapis.com/cmip6/pangeo-cmip6.csv",
                              usecols=["source_id", "experiment_id", "member_id",
                                       "table_id", "variable_id", "zstore", "version"])
    hit = CATALOG[(CATALOG.source_id == C.CMIP6_MODEL) & (CATALOG.variable_id == "tos")
                  & (CATALOG.table_id == "Omon") & (CATALOG.experiment_id == exp)
                  & (CATALOG.member_id == C.CMIP6_MEMBER)].sort_values("version")
    ds = xr.open_zarr(hit.iloc[-1]["zstore"], storage_options={"token": "anon"},
                      consolidated=True)
    lat2, lon2 = ds["latitude"].values, ds["longitude"].values
    ocean = np.isfinite(ds["tos"].isel(time=0).values)
    jj, ii = np.nonzero(ocean)
    _, k = cKDTree(unit_sphere(lat2[jj, ii], lon2[jj, ii])).query(
        unit_sphere(WPS["lat"], WPS["lon"]))
    t0, t1 = f"{table.year.min()}-01-01", f"{table.year.max()}-12-31"
    sub = ds["tos"].sel(time=slice(t0, t1))
    vals = np.asarray(sub.values, float)[:, jj[k], ii[k]] + 273.15   # degC -> K
    times = pd.to_datetime(sub["time"].values)
    table = table.copy()
    table["date"] = pd.to_datetime(table["year"] * 1000 + table["doy"], format="%Y%j")
    parts = []
    for n, w in WPS.iterrows():
        want = table[(table.route == w.route) & (table.waypoint == w.waypoint)]["date"]
        s = pd.Series(vals[:, n], index=times).sort_index()
        s = s.reindex(s.index.union(want)).interpolate("time", limit_direction="both")
        parts.append(pd.DataFrame({"date": want.to_numpy(), "route": w.route,
                                   "waypoint": w.waypoint, "tos": s.reindex(want).to_numpy()}))
    out = table.merge(pd.concat(parts), on=["date", "route", "waypoint"], how="left")
    return out.drop(columns="date")""",
"""# =============================================================================
# 0.4  Write the three CMIP6 files (skipped if they exist)
# =============================================================================
for exp in C.SCENARIOS:
    out = C.CMIP6_DIR / f"cmip6_{exp}.csv"
    if out.exists():
        print(f"  exists   {out.name}")
        continue
    print(f"  building {out.name} ...")
    add_tos(atmosphere_table(exp), exp).to_csv(out, index=False)
    print(f"  wrote    {out.name}")""",
], "0_Download_Data.ipynb")


# =============================================================================
# 1  DATA PREPARATION
# =============================================================================
nb([
"""MD:# 1 - Data preparation

From the raw ERA5 files to the table the models read:

1. **Read** the hourly ERA5 file of each of the 13 waypoints (with checks).
2. **Hourly -> daily**: the target is the **daily maximum** of Hs; every predictor is a **daily mean** (the only thing a CMIP6 daily file has).
3. **60 features** built from wind, pressure, SST, position and season.
4. **Split by years**: train 1979-2010, validation 2011-2017, test 2018-2024.

Output (in `data/work/`): `daily.parquet`, `temp_climatology.parquet`, `features.parquet`, `splits.npz`.""",
SETUP,
"""# =============================================================================
# 1.1  Read every waypoint (hourly)
# =============================================================================
# Each file is a ZIP holding two NetCDF files: waves (0.5 deg grid) and
# wind/pressure/SST (0.25 deg grid). read_waypoint_hourly() checks that:
#   - each member is recognised by its content, not its file name,
#   - both members cover exactly the same hours,
#   - each member sits on its own ERA5 grid near the requested point,
#   - every variable is inside its physical range (catches unit mistakes).
# Three waypoints (Lisbon, New York on Lisbon-NY, Channel) have their two
# members 27.8 km apart because of the two grids; that is expected and kept.
missing = [w["wp_key"] for w in C.WAYPOINTS if not wp.era5_file(w).exists()]
assert not missing, f"ERA5 files missing (run notebook 0): {missing}"

hourly = {w["wp_key"]: wp.read_waypoint_hourly(w) for w in C.WAYPOINTS}
for k, h in hourly.items():
    print(f"  {k:<44} {len(h):>8,} hours   {h.index[0].date()} -> {h.index[-1].date()}")""",
"""# =============================================================================
# 1.2  Hourly -> daily
# =============================================================================
# THE RULE: the target (hs_max) is the MAXIMUM of the 24 hourly Hs values; every
# predictor is the daily MEAN. Wind speed is later taken from the mean wind
# VECTOR, because that is the only wind speed CMIP6 can give.
# Units: pressure Pa -> hPa, SST K -> degC.
# A day with fewer than 20 valid hours becomes NaN (never silently kept).
daily = pd.concat([wp.aggregate_to_daily(h) for h in hourly.values()])
daily = (daily.rename_axis("date").reset_index()
              .sort_values(["wp_key", "date"], kind="mergesort").reset_index(drop=True))
del hourly

n_days = daily.groupby("wp_key").size()
assert n_days.nunique() == 1, "waypoints cover different periods"
print(f"daily table: {len(daily):,} rows = {daily['wp_key'].nunique()} waypoints x {n_days.iloc[0]:,} days")
print(f"period     : {daily['date'].min().date()} -> {daily['date'].max().date()}")
print(f"missing    : target {daily[C.TARGET].isna().sum()},  drivers "
      f"{daily[['u10','v10','msl','sst']].isna().any(axis=1).sum()}")
daily[[C.TARGET, "u10", "v10", "msl", "sst"]].describe().round(2)""",
"""# =============================================================================
# 1.3  The 60 features
# =============================================================================
# 15 base : u, v, wind speed (spd), spd^2, wind direction (sin, cos), pressure,
#           SST, SST anomaly, lat, lon, season (2 harmonics)
# 20 lags : spd, spd^2, pressure, u, v  at 1, 2, 3, 5 days back
# 22 rolling windows over 2, 3, 5, 10 days ENDING TODAY: spd mean/max/std,
#           pressure mean/min, spd^2 sums over 3 and 5 days
#  3 changes: pressure change over 1 and 2 days, speed change over 1 day
#
# - Everything looks BACKWARD only and is computed one waypoint at a time
#   (a window must never mix two waypoints).
# - The SST anomaly is measured from a climatology of the TRAINING years only,
#   saved so notebook 4 uses exactly the same baseline for CMIP6.
# - The first 9 days of each waypoint have no full 10-day history: dropped.
clim = wp.fit_temp_climatology(daily)
feat = wp.build_feature_table(daily, clim)

print(f"features: {len(wp.FEATURES)}")
print(f"rows    : {len(feat):,}  ({len(daily) - len(feat)} warm-up rows dropped)")
assert np.isfinite(feat[wp.FEATURES].to_numpy()).all()
assert np.isfinite(feat[C.TARGET].to_numpy()).all()
feat[["wp_key", "date", C.TARGET] + wp.FEATURES[:8]].head()""",
"""# =============================================================================
# 1.4  Split by years - never at random
# =============================================================================
# A random split would put the same storm in train and test and flatter the
# scores. The 9 days right after each split boundary are also removed, so no
# training day sits inside the history of a validation or test day.
#   train      1979-2010  -> fit the models
#   validation 2011-2017  -> early stopping and every choice
#   test       2018-2024  -> opened once, only to report
idx = wp.make_splits(feat)
for nm, ix in idx.items():
    d = feat["date"].iloc[ix]
    print(f"  {nm:<6} {len(ix):>8,} rows   {d.min().date()} -> {d.max().date()}")""",
"""# =============================================================================
# 1.5  A look at one waypoint and save everything
# =============================================================================
one = feat[feat["wp_key"] == "Halifax_to_Liverpool | Mid Atlantic 55N"]
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.plot(one["date"], one[C.TARGET], lw=0.4, color="#0B3C5D")
for (a, b), col, lab in ((C.VAL_YEARS, "#E8A33D", "validation"), (C.TEST_YEARS, "#C0504D", "test")):
    ax.axvspan(pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{b}-12-31"), color=col, alpha=0.15, label=lab)
ax.set_ylabel("daily max Hs (m)"); ax.set_title("Mid Atlantic 55N - the target, 1979-2024"); ax.legend()
fig.tight_layout(); fig.savefig(C.FIG_DIR / "1_target_one_waypoint.png", dpi=150); plt.show()

daily.to_parquet(C.WORK_DIR / "daily.parquet", index=False)
clim.to_parquet(C.WORK_DIR / "temp_climatology.parquet", index=False)
feat.to_parquet(C.WORK_DIR / "features.parquet", index=False)
np.savez(C.WORK_DIR / "splits.npz", **idx)
print("saved to", C.WORK_DIR.relative_to(C.ROOT))""",
], "1_Data_Preparation.ipynb")


# =============================================================================
# 2  FIRST MODEL
# =============================================================================
nb([
"""MD:# 2 - The first model (XGBoost, mean)

* **Baselines** first, so the model has something to beat.
* **The first model**: XGBoost trained with squared error, 5 seeds averaged. The 5 trained models are loaded from `models/` (the exact files behind the results in the presentation). Set `RETRAIN = True` to train them again instead (a re-train can differ in the 4th decimal because of CPU thread order).
* **Scores on the test years 2018-2024** on all days, the top 5% and the top 2% (chosen by the TRUE wave height).""",
SETUP,
"""# =============================================================================
# 2.1  Load the prepared data (notebook 1)
# =============================================================================
feat = pd.read_parquet(C.WORK_DIR / "features.parquet")
idx = dict(np.load(C.WORK_DIR / "splits.npz"))
X = feat[wp.FEATURES].to_numpy(np.float64)      # trees read the raw features
Y = feat[C.TARGET].to_numpy(np.float64)
tr, va, te = idx["train"], idx["val"], idx["test"]
print({k: len(v) for k, v in idx.items()})""",
"""# =============================================================================
# 2.2  Baselines - simple predictors fitted on the training years
# =============================================================================
# Climatology    : the average wave for this waypoint and this day of the year
# Persistence    : today's wave = yesterday's wave. NOT usable for the future
#                  (CMIP6 has no waves) - shown only as a reference
# Wind power law : Hs = a * U^b, fitted on train
# Linear (OLS)   : least squares on all 60 features (standardised on train)
doy = feat["date"].dt.dayofyear.clip(upper=365).to_numpy()
wpk = feat["wp_key"].to_numpy()
spd = feat["spd"].to_numpy()

clim_tab = pd.DataFrame({"wp": wpk[tr], "doy": doy[tr], "y": Y[tr]}).groupby(["wp", "doy"])["y"].mean()
def p_clim(rows):
    return pd.MultiIndex.from_arrays([wpk[rows], doy[rows]]).map(clim_tab).to_numpy(float)

def p_pers(rows):
    return Y[rows - 1]           # row - 1 is the previous day at the same waypoint

m = spd[tr] >= 1.0
b_exp, _ = np.polyfit(np.log(spd[tr][m]), np.log(Y[tr][m]), 1)
U = np.power(np.maximum(spd[tr], 0.1), b_exp)
a_fac = float((Y[tr] * U).sum() / (U * U).sum())
def p_wind(rows):
    return a_fac * np.power(np.maximum(spd[rows], 0.1), b_exp)

MU, SD = X[tr].mean(axis=0), X[tr].std(axis=0)
Z = (X - MU) / SD
beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), Z[tr]]), Y[tr], rcond=None)
def p_ols(rows):
    return np.column_stack([np.ones(len(rows)), Z[rows]]) @ beta

BASELINES = {"Climatology": p_clim, "Persistence (reference)": p_pers,
             "Wind power law": p_wind, "Linear (OLS)": p_ols}
print(f"wind power law: Hs = {a_fac:.4f} * U^{b_exp:.3f}")""",
"""# =============================================================================
# 2.3  The first model - load the 5 saved boosters (or re-train them)
# =============================================================================
RETRAIN = False

if RETRAIN:
    import xgboost as xgb
    dtr = xgb.DMatrix(X[tr], label=Y[tr], feature_names=wp.FEATURES)
    dva = xgb.DMatrix(X[va], label=Y[va], feature_names=wp.FEATURES)
    first_model = []
    for s in C.SEEDS:
        b = xgb.train({**C.XGB_PARAMS, "objective": "reg:squarederror",
                       "eval_metric": "rmse", "seed": s},
                      dtr, num_boost_round=C.NUM_ROUNDS, evals=[(dva, "val")],
                      verbose_eval=False,
                      callbacks=[xgb.callback.EarlyStopping(
                          rounds=C.PATIENCE, metric_name="rmse", data_name="val",
                          save_best=True)])
        print(f"  seed {s}: {b.best_iteration + 1} trees")
        first_model.append(b)
else:
    first_model = wp.load_models("mean")
    print(f"loaded {len(first_model)} boosters: " +
          ", ".join(f"{b.num_boosted_rounds()} trees" for b in first_model))""",
"""# =============================================================================
# 2.4  Scores on the TEST years (2018-2024)
# =============================================================================
# Top 5% / Top 2% = the days whose TRUE wave is in the highest 5% / 2% of the
# test period. MAE = average error in metres; Bias = prediction - truth
# (negative = the model is too low).
preds = {"First model": wp.predict(first_model, X[te])}
preds.update({name: f(te) for name, f in BASELINES.items()})
masks = wp.subset_masks(Y[te])
for sub, (mk, thr) in masks.items():
    print(f"  {sub:<7} n = {mk.sum():>6,}" + ("" if sub == "All" else f"   true Hs >= {thr:.3f} m"))

scores = wp.score_table(Y[te], preds)
scores.to_csv(C.OUT_DIR / "2_first_model_test_scores.csv")
scores[["n", "MAE", "RMSE", "R2", "Bias", "MaxError"]].round(4)""",
"""# =============================================================================
# 2.5  What the scores say
# =============================================================================
s = scores["MAE"].unstack()
print(f"All days : first model {s.loc['All','First model']:.4f} m  vs best usable baseline "
      f"(Linear) {s.loc['All','Linear (OLS)']:.4f} m")
print(f"Top 2%   : first model {s.loc['Top 2%','First model']:.4f} m, bias "
      f"{scores.loc[('Top 2%','First model'),'Bias']:+.4f} m  -> too LOW on the biggest seas")

p, y = preds["First model"], Y[te]
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y, p, s=2, alpha=0.25, color="#0B3C5D")
ax.plot([0, 16], [0, 16], color="#C0504D", lw=1)
ax.set_xlabel("true daily max Hs (m)"); ax.set_ylabel("first model (m)")
ax.set_title("First model on the test years"); fig.tight_layout()
fig.savefig(C.FIG_DIR / "2_first_model_scatter.png", dpi=150); plt.show()""",
], "2_First_Model.ipynb")


# =============================================================================
# 3  TAU MODEL
# =============================================================================
nb([
"""MD:# 3 - The tau model (XGBoost, quantile tau = 0.80)

The first model aims at the **average** wave, so on the biggest seas it is too low.
The tau model is trained with the **quantile loss at tau = 0.80**: it aims at the value the sea stays under on 80% of days with the same weather. It is a little worse on ordinary days and better on storm days.

This notebook compares the two on the test years, and measures **how big the error is for each class of wave height**. That table is the MAE added to the future waves in notebook 4.""",
SETUP,
"""# =============================================================================
# 3.1  Data and both models
# =============================================================================
feat = pd.read_parquet(C.WORK_DIR / "features.parquet")
idx = dict(np.load(C.WORK_DIR / "splits.npz"))
X = feat[wp.FEATURES].to_numpy(np.float64)
Y = feat[C.TARGET].to_numpy(np.float64)
te = idx["test"]

first_model = wp.load_models("mean")        # notebook 2
tau_model = wp.load_models("q80")           # reg:quantileerror, quantile_alpha 0.80
# (to re-train it: the code of notebook 2.3 with objective "reg:quantileerror",
#  quantile_alpha 0.80 and eval_metric "quantile")
preds = {"First model": wp.predict(first_model, X[te]),
         "Tau model": wp.predict(tau_model, X[te])}""",
"""# =============================================================================
# 3.2  The two models side by side on the test years
# =============================================================================
scores = wp.score_table(Y[te], preds)
scores.to_csv(C.OUT_DIR / "3_first_vs_tau_test_scores.csv")
print(scores["MAE"].unstack().round(4).to_string())
print()
print("cover = share of days where the truth is BELOW the tau model "
      f"(asked for 0.80): {np.mean(Y[te] <= preds['Tau model']):.4f}")
scores[["n", "MAE", "RMSE", "R2", "Bias", "MaxError"]].round(4)""",
"""# =============================================================================
# 3.3  The design view: the worst wave on the route each day
# =============================================================================
# A ship meets the worst sea anywhere on its route, so from here on each day is
# ONE number: the maximum over the 13 waypoints (truth and each model).
day = feat["date"].to_numpy()[te]
area = (pd.DataFrame({"date": day, "truth": Y[te], "first": preds["First model"],
                      "tau": preds["Tau model"]})
          .groupby("date")[["truth", "first", "tau"]].max())
print(f"{len(area):,} test days, one value per day")""",
"""# =============================================================================
# 3.4  MAE by wave-height class (classes of the TRUE wave)
# =============================================================================
# The error grows with the wave. This table is what notebook 4 adds to each
# predicted wave, using the class the predicted wave falls in.
mae_first = wp.mae_by_class(area["truth"], area["first"])
mae_tau = wp.mae_by_class(area["truth"], area["tau"])
mae_table = pd.DataFrame({"class": mae_first["class"], "n": mae_first["n"],
                          "MAE first model": mae_first["MAE"],
                          "MAE tau model": mae_tau["MAE"]})
mae_table.to_csv(C.OUT_DIR / "3_mae_by_wave_class.csv", index=False)

x = np.arange(len(mae_table))
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(x - 0.2, mae_table["MAE first model"], 0.4, label="first model", color="#0B3C5D")
ax.bar(x + 0.2, mae_table["MAE tau model"], 0.4, label="tau model", color="#E8A33D")
ax.set_xticks(x); ax.set_xticklabels(mae_table["class"])
ax.set_ylabel("MAE (m)"); ax.set_xlabel("true wave height class")
ax.set_title("Test years 2018-2024: the error grows with the wave"); ax.legend()
fig.tight_layout(); fig.savefig(C.FIG_DIR / "3_mae_by_wave_class.png", dpi=150); plt.show()
mae_table.round(3)""",
], "3_Tau_Model.ipynb")


# =============================================================================
# 4  FUTURE
# =============================================================================
nb([
"""MD:# 4 - The future: CMIP6, wave heights + MAE, and storms

1. **Bias-correct CMIP6** against ERA5 with quantile delta mapping (QDM), per waypoint and per month.
2. **Build the same 60 features** with the same function and the saved SST climatology.
3. **Run both models** and keep, for each day, the worst wave over the 13 waypoints.
4. **Add the MAE** of each wave's class (notebook 3) -> the design value.
5. **Strongest wave** per scenario and **storm count** above one fixed bar.
6. **Excel**: one sheet for SSP2-4.5 and one for SSP5-8.5, one row per day.

The future is always compared with **CMIP6 historical**, never with ERA5, so the climate model's own error cancels.""",
SETUP,
"""# =============================================================================
# 4.1  Load ERA5 (notebook 1), the MAE table (notebook 3) and CMIP6
# =============================================================================
daily = pd.read_parquet(C.WORK_DIR / "daily.parquet")
clim = pd.read_parquet(C.WORK_DIR / "temp_climatology.parquet")
mae_table = pd.read_csv(C.OUT_DIR / "3_mae_by_wave_class.csv")
MAE_FIRST = mae_table.rename(columns={"MAE first model": "MAE"})[["class", "MAE"]]
MAE_TAU = mae_table.rename(columns={"MAE tau model": "MAE"})[["class", "MAE"]]
ERA5_KEYS = sorted(daily["wp_key"].unique())

CMIP_TO_ERA5 = {"uas": "u10", "vas": "v10", "psl": "msl", "tos": "sst"}
raw = {}
for sc in C.SCENARIOS:
    d = pd.read_csv(C.CMIP6_DIR / f"cmip6_{sc}.csv")
    d["psl"] = d["psl"] * 0.01          # Pa -> hPa   (same units as ERA5,
    d["tos"] = d["tos"] - 273.15        # K  -> degC   BEFORE the correction)
    d["wp_key"] = d["route"] + " | " + d["waypoint"]
    d["date"] = (pd.to_datetime(d["year"].astype(str) + "-01-01")
                 + pd.to_timedelta(d["doy"] - 1, unit="D"))
    d = d[d["wp_key"].isin(ERA5_KEYS)]   # only the 13 waypoints the model knows
    raw[sc] = d.sort_values(["wp_key", "date"], kind="mergesort").reset_index(drop=True)
    print(f"  {sc:<11} {len(raw[sc]):>8,} rows   {raw[sc]['year'].min()}-{raw[sc]['year'].max()}")""",
"""# =============================================================================
# 4.2  Bias correction - quantile delta mapping
# =============================================================================
# Fitted on 1979-2014 (ERA5 and CMIP6 historical overlap), for each variable,
# waypoint and calendar month (4 x 13 x 12 = 624 corrections), then applied to
# all three scenarios. QDM removes CMIP6's bias but KEEPS its projected change
# at every quantile (plain quantile mapping would erase it).
obs = daily[daily["date"].dt.year.between(*C.QDM_YEARS)].copy()
obs["month"] = obs["date"].dt.month
cor = {k: v.assign(month=v["date"].dt.month) for k, v in raw.items()}
g_obs = obs.groupby(["wp_key", "month"]).indices
g_mod = {k: cor[k].groupby(["wp_key", "month"]).indices for k in cor}
hy = cor["historical"]["date"].dt.year.to_numpy()
in_cal = (hy >= C.QDM_YEARS[0]) & (hy <= C.QDM_YEARS[1])

for cv, ev in CMIP_TO_ERA5.items():
    o_col = obs[ev].to_numpy(float)
    before = {k: cor[k][cv].to_numpy(float).copy() for k in cor}   # uncorrected
    col = {k: cor[k].columns.get_loc(cv) for k in cor}
    for key in ERA5_KEYS:
        for mo in range(1, 13):
            oh = o_col[g_obs[(key, mo)]]
            ih = g_mod["historical"][(key, mo)]
            mh = before["historical"][ih[in_cal[ih]]]
            for k in cor:
                ix = g_mod[k][(key, mo)]
                cor[k].iloc[ix, col[k]] = wp.qdm(oh, mh, before[k][ix])

h = cor["historical"][in_cal]
for cv, ev in CMIP_TO_ERA5.items():
    print(f"  {ev:<4} bias before {raw['historical'][in_cal][cv].mean() - obs[ev].mean():+8.4f}"
          f"   after {h[cv].mean() - obs[ev].mean():+8.4f}")""",
"""# =============================================================================
# 4.3  The same 60 features, then both models
# =============================================================================
# Same function as notebook 1 and the SAME saved SST climatology, so the future
# SST anomaly is measured from the 1979-2010 baseline (that is where warming shows).
first_model, tau_model = wp.load_models("mean"), wp.load_models("q80")
area = {}
for sc in C.SCENARIOS:
    d = cor[sc].rename(columns=CMIP_TO_ERA5).assign(**{C.TARGET: np.nan})
    d = d[["wp_key", "date", "lat", "lon", "u10", "v10", "msl", "sst", C.TARGET]]
    f = wp.build_feature_table(d.sort_values(["wp_key", "date"], kind="mergesort"), clim)
    Xf = f[wp.FEATURES].to_numpy(np.float64)
    t = pd.DataFrame({"date": f["date"], "first": wp.predict(first_model, Xf),
                      "tau": wp.predict(tau_model, Xf)})
    # the worst wave on the route that day
    area[sc] = t.groupby("date")[["first", "tau"]].max().sort_index()
    print(f"  {sc:<11} {len(f):>8,} waypoint-days -> {len(area[sc]):,} days")""",
"""# =============================================================================
# 4.4  Wave heights + MAE, and the strongest wave of each scenario
# =============================================================================
# Each day's predicted wave + the MAE of the class it falls in (notebook 3).
for sc in C.SCENARIOS:
    a = area[sc]
    a["MAE first"] = wp.mae_for(a["first"], MAE_FIRST)
    a["first + MAE"] = a["first"] + a["MAE first"]
    a["MAE tau"] = wp.mae_for(a["tau"], MAE_TAU)
    a["tau + MAE"] = a["tau"] + a["MAE tau"]

rows = []
for sc in C.SCENARIOS:
    a = area[sc]
    i1, i2 = a["first"].idxmax(), a["tau"].idxmax()
    rows.append({"scenario": sc,
                 "first model max (m)": a.loc[i1, "first"], "+ MAE": a.loc[i1, "MAE first"],
                 "first model design (m)": a.loc[i1, "first + MAE"],
                 "tau model max (m)": a.loc[i2, "tau"], "+ MAE ": a.loc[i2, "MAE tau"],
                 "tau model design (m)": a.loc[i2, "tau + MAE"]})
strongest = pd.DataFrame(rows).set_index("scenario")
strongest.to_csv(C.OUT_DIR / "4_strongest_wave.csv")
strongest.round(2)""",
"""# =============================================================================
# 4.5  Storms per year, above ONE fixed bar
# =============================================================================
# Tau model + MAE. The bar is fixed once from the HISTORICAL run (its 99th
# percentile) and used unchanged for both futures, so the futures are compared
# on the same ruler. Days above the bar that are at most 3 days apart are one storm.
bar = float(np.quantile(area["historical"]["tau + MAE"], 0.99))
rows = []
for sc in C.SCENARIOS:
    v = area[sc]["tau + MAE"].to_numpy()
    n = len(wp.find_storms(v, bar))
    years = len(v) / 365.25
    rows.append({"scenario": sc, "years": round(years, 1), "storms": n,
                 "storms per year": n / years})
storms = pd.DataFrame(rows).set_index("scenario")
storms.to_csv(C.OUT_DIR / "4_storms_per_year.csv")
print(f"fixed bar = historical p99 of (tau model + MAE) = {bar:.3f} m")

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(["Historical\\n1979-2014", "SSP2-4.5\\n2026-2055", "SSP5-8.5\\n2026-2055"],
       storms["storms per year"], color=["#8A949B", "#2A7F8F", "#C0504D"])
for i, v in enumerate(storms["storms per year"]):
    ax.text(i, v + 0.05, f"{v:.2f}", ha="center")
ax.set_ylabel(f"storms per year above {bar:.2f} m"); fig.tight_layout()
fig.savefig(C.FIG_DIR / "4_storms_per_year.png", dpi=150); plt.show()
storms.round(2)""",
"""# =============================================================================
# 4.6  The Excel file: one sheet per scenario, one row per day
# =============================================================================
names = {"ssp245": "SSP2-4.5 (2026-2055)", "ssp585": "SSP5-8.5 (2026-2055)"}
cols = {"first": "Hs first model (m)", "MAE first": "MAE first model (m)",
        "first + MAE": "Hs first model + MAE (m)", "tau": "Hs tau model (m)",
        "MAE tau": "MAE tau model (m)", "tau + MAE": "Hs tau model + MAE (m)"}
xlsx = C.OUT_DIR / "wave_heights_2026_2055.xlsx"
with pd.ExcelWriter(xlsx) as xw:
    for sc, sheet in names.items():
        t = area[sc][list(cols)].rename(columns=cols).round(3)
        t.index = t.index.date
        t.rename_axis("Date").to_excel(xw, sheet_name=sheet)
print("wrote", xlsx.relative_to(C.ROOT))
area["ssp585"][list(cols)].rename(columns=cols).head().round(3)""",
], "4_Future_Projection.ipynb")
print("notebooks written")
