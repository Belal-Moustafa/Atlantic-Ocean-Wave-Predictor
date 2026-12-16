"""
wave_pipeline.py - the functions the notebooks call.

Everything here is copied from the full 44-step research notebook, with the
logic unchanged and the long printouts removed, so the short notebooks give
the same numbers as the full one.

Sections
    1. Reading ERA5 (hourly)            -> read_waypoint_hourly
    2. Hourly -> daily                  -> aggregate_to_daily
    3. The 60 features                  -> fit_temp_climatology, build_feature_table
    4. The chronological split          -> make_splits
    5. Metrics                          -> metrics, subset_masks
    6. The saved models                 -> load_models, predict
    7. CMIP6 bias correction (QDM)      -> qdm
    8. MAE by wave class, storms        -> mae_by_class, add_mae, find_storms
"""
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

import config as C


# =============================================================================
# 1. READING ERA5
# =============================================================================
# Physical limits in the units ERA5 stores. They are a trap for unit mistakes
# (hPa instead of Pa, degC instead of K), not a climate filter.
PHYSICAL_RANGE = {
    "swh": (0.0, 25.0), "mwp": (0.5, 30.0), "mwd": (0.0, 360.01),
    "u10": (-80.0, 80.0), "v10": (-80.0, 80.0),
    "msl": (85_000.0, 112_000.0), "sst": (265.0, 320.0),
}
WAVE_VARS = ("swh", "mwp", "mwd")
SFC_VARS = ("u10", "v10", "msl", "sst")
ERA5_GRID = {"wave": 0.50, "surface": 0.25}   # ERA5 waves and air use two grids


def safe_name(text):
    """File-name form of a waypoint name, e.g. 'Mid Atlantic 42N' -> 'Mid_Atlantic_42N'."""
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def era5_file(wp):
    """Where the ERA5 file of one waypoint is expected on disk."""
    return C.ERA5_DIR / f"era5ts_{wp['route']}_{safe_name(wp['waypoint'])}.nc"


def _open_nc(path):
    import xarray as xr
    last = None
    for eng in ("h5netcdf", "netcdf4", None):
        try:
            return xr.open_dataset(path, engine=eng)
        except Exception as exc:          # noqa: BLE001
            last = exc
    raise RuntimeError(f"no NetCDF engine could open {Path(path).name}: {last}")


def _member_to_frame(path):
    """One NetCDF member -> float64 DataFrame indexed by time, plus its position."""
    ds = _open_nc(path).load()
    ds.close()
    tname = [c for c in ds.coords if "time" in str(c).lower()][0]
    index = pd.DatetimeIndex(pd.to_datetime(ds[tname].values), name="time")
    # float64 BEFORE any arithmetic: float32 sums of ~400,000 pressures differ
    # between machines.
    data = {str(v): np.asarray(ds[v].values, dtype="float64").ravel()
            for v in ds.data_vars}
    lat = float(np.ravel(ds["latitude"].values)[0])
    lon = float(np.ravel(ds["longitude"].values)[0])
    return pd.DataFrame(data, index=index), lat, lon


def _on_grid(value, spacing, tol=1e-6):
    return abs((value / spacing) - round(value / spacing)) < tol


def read_waypoint_hourly(wp):
    """Read one waypoint's ERA5 file (a ZIP holding a wave and a surface file).

    Checks: each member is recognised by its CONTENT, the two members cover the
    same hours, each sits on its own ERA5 grid near the requested point, and
    every variable is inside its physical range.
    """
    path = era5_file(wp)
    parts, pos = {}, {}
    tmp = Path(tempfile.mkdtemp(prefix="era5read_"))
    try:
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                local = tmp / Path(member).name
                with zf.open(member) as src, open(local, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                frame, lat, lon = _member_to_frame(local)
                os.remove(local)
                cols = set(frame.columns)
                kind = ("wave" if set(WAVE_VARS) <= cols else
                        "surface" if set(SFC_VARS) <= cols else None)
                if kind is None or kind in parts:
                    raise ValueError(f"{wp['wp_key']}: unexpected member {member}")
                parts[kind], pos[kind] = frame, (lat, lon)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    wave, sfc = parts["wave"], parts["surface"]
    for f in (wave, sfc):
        assert not f.index.has_duplicates and f.index.is_monotonic_increasing
    df = wave.join(sfc, how="outer", validate="one_to_one")
    assert len(wave.index.symmetric_difference(sfc.index)) == 0, "time axes differ"

    # Waves (0.5 deg) and wind/pressure (0.25 deg) are snapped to different
    # grids, so 3 waypoints have their two members 27.8 km apart. That is kept;
    # the canonical position is the WAVE position, where the target lives.
    for kind, (lat, lon) in pos.items():
        step = ERA5_GRID[kind]
        assert _on_grid(lat, step) and _on_grid(lon, step), f"{kind} not on grid"
        assert max(abs(lat - wp["lat"]), abs(lon - wp["lon"])) <= step / 2 + 1e-6

    for var, (lo, hi) in PHYSICAL_RANGE.items():
        x = df[var].to_numpy()
        x = x[np.isfinite(x)]
        if x.size and (x.min() < lo or x.max() > hi):
            raise ValueError(f"{wp['wp_key']}: {var} outside {lo}..{hi} - unit error")

    df.insert(0, "wp_key", wp["wp_key"])
    df.insert(1, "lat", pos["wave"][0])
    df.insert(2, "lon", pos["wave"][1])
    return df


# =============================================================================
# 2. HOURLY -> DAILY   (the rule the whole project rests on)
# =============================================================================
# The TARGET may use the hourly record (daily max of Hs).
# Every PREDICTOR must be a daily MEAN - a CMIP6 daily file contains nothing else.
DAILY_RANGE = {"hs_max": (0.0, 25.0), "u10": (-60.0, 60.0), "v10": (-60.0, 60.0),
               "msl": (880.0, 1085.0), "sst": (-2.5, 40.0)}


def aggregate_to_daily(hourly):
    """One waypoint's hourly frame -> one row per UTC day."""
    day = hourly.index.floor("D")
    out = {C.TARGET: hourly["swh"].groupby(day).max()}          # the target
    for var in SFC_VARS:                                          # the drivers
        out[var] = hourly[var].groupby(day).mean()
    for var in ("swh",) + SFC_VARS:                               # valid hours
        out[f"n_{var}"] = hourly[var].groupby(day).count()
    daily = pd.DataFrame(out)

    full = pd.date_range(hourly.index[0].floor("D"), hourly.index[-1].floor("D"),
                         freq="D", name="date")
    daily = daily.reindex(full)
    for var in ("swh",) + SFC_VARS:
        daily[f"n_{var}"] = daily[f"n_{var}"].fillna(0).astype("int16")

    daily["msl"] = daily["msl"] / 100.0          # Pa  -> hPa
    daily["sst"] = daily["sst"] - 273.15         # K   -> degC

    # a day with fewer than 20 valid hours becomes an explicit NaN
    daily.loc[daily["n_swh"] < C.MIN_HOURS_PER_DAY, C.TARGET] = np.nan
    for var in SFC_VARS:
        daily.loc[daily[f"n_{var}"] < C.MIN_HOURS_PER_DAY, var] = np.nan

    daily.insert(0, "wp_key", str(hourly["wp_key"].iloc[0]))
    daily.insert(1, "lat", float(hourly["lat"].iloc[0]))
    daily.insert(2, "lon", float(hourly["lon"].iloc[0]))

    for var, (lo, hi) in DAILY_RANGE.items():
        x = daily[var].to_numpy()
        x = x[np.isfinite(x)]
        if x.size and (x.min() < lo or x.max() > hi):
            raise ValueError(f"daily {var} outside {lo}..{hi}")
    return daily


# =============================================================================
# 3. THE 60 FEATURES
# =============================================================================
BASE_FEATURES = ["u", "v", "spd", "spd2", "dir_sin", "dir_cos", "psl", "temp",
                 "temp_anom", "lat", "lon", "doy_sin", "doy_cos", "doy_sin2",
                 "doy_cos2"]
LAG_CHANNELS = ("spd", "spd2", "psl", "u", "v")
ROLL_OPS = {"spd": ("mean", "max", "std"), "psl": ("mean", "min")}
SUM_WINDOWS = {"spd2": (3, 5)}
DIFFS = {"psl": (1, 2), "spd": (1,)}

FEATURES = (
    BASE_FEATURES
    + [f"{ch}_lag{k}" for ch in LAG_CHANNELS for k in C.LAG_DAYS]
    + [f"{ch}_{op}{w}" for ch, ops in ROLL_OPS.items() for op in ops
       for w in C.ROLL_WINDOWS]
    + [f"{ch}_sum{w}" for ch, ws in SUM_WINDOWS.items() for w in ws]
    + [f"{ch}_d{o}" for ch, os_ in DIFFS.items() for o in os_]
)
assert len(FEATURES) == 60


def fit_temp_climatology(daily, years=C.TRAIN_YEARS):
    """Day-of-year SST climatology per waypoint, from TRAINING years only.

    Smoothed with a +-7 day window that wraps around the year end. Saved and
    reused for CMIP6, so the future's temp_anom is measured from the same zero.
    """
    tr = daily[daily["date"].dt.year.between(*years)].copy()
    tr["doy"] = tr["date"].dt.dayofyear.clip(upper=365)
    out = []
    for wp, d in tr.groupby("wp_key", sort=True):
        clim = d.groupby("doy")["sst"].mean().reindex(range(1, 366))
        clim = clim.interpolate(limit_direction="both")
        sm = (pd.concat([clim, clim, clim]).rolling(15, center=True).mean()
              .iloc[len(clim):2 * len(clim)])
        out.append(pd.DataFrame({"wp_key": wp, "doy": sm.index,
                                 "sst_clim": sm.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def _features_one_waypoint(d, clim_wp):
    """d = ONE waypoint's daily rows in date order. Every lag and window looks
    BACKWARD only and stays inside this waypoint."""
    f = pd.DataFrame(index=d.index)
    doy = d["date"].dt.dayofyear.clip(upper=365)
    f["u"], f["v"] = d["u10"], d["v10"]
    f["spd"] = np.hypot(d["u10"], d["v10"])        # speed of the MEAN wind vector
    f["spd2"] = f["spd"] ** 2                       # ~ wind stress
    safe = f["spd"].where(f["spd"] > 0)
    f["dir_sin"] = (d["v10"] / safe).fillna(0.0)
    f["dir_cos"] = (d["u10"] / safe).fillna(0.0)
    f["psl"] = d["msl"]
    f["temp"] = d["sst"]
    f["temp_anom"] = d["sst"].to_numpy() - doy.map(clim_wp).to_numpy()
    f["lat"], f["lon"] = d["lat"], d["lon"]
    ang = 2.0 * np.pi * doy / 365.25
    f["doy_sin"], f["doy_cos"] = np.sin(ang), np.cos(ang)
    f["doy_sin2"], f["doy_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    for ch in LAG_CHANNELS:                         # lags: strictly backward
        for k in C.LAG_DAYS:
            f[f"{ch}_lag{k}"] = f[ch].shift(k)
    for ch, ops in ROLL_OPS.items():                # windows END today
        for op in ops:
            for w in C.ROLL_WINDOWS:
                f[f"{ch}_{op}{w}"] = getattr(f[ch].rolling(w, min_periods=w), op)()
    for ch, ws in SUM_WINDOWS.items():
        for w in ws:
            f[f"{ch}_sum{w}"] = f[ch].rolling(w, min_periods=w).sum()
    for ch, orders in DIFFS.items():                # backward differences
        for o in orders:
            s = f[ch]
            for _ in range(o):
                s = s.diff()
            f[f"{ch}_d{o}"] = s
    return f[FEATURES]


def build_feature_table(daily, clim):
    """Features for every waypoint, one waypoint at a time. The first days of
    each waypoint (no full 10-day history yet) are DROPPED, not filled."""
    lookup = {wp: g.set_index("doy")["sst_clim"] for wp, g in clim.groupby("wp_key")}
    parts = []
    for wp, d in daily.groupby("wp_key", sort=True):
        d = d.sort_values("date", kind="mergesort")
        f = _features_one_waypoint(d, lookup[wp])
        block = pd.concat([d[["wp_key", "date", C.TARGET]].reset_index(drop=True),
                           f.reset_index(drop=True)], axis=1)
        parts.append(block.dropna(subset=FEATURES).reset_index(drop=True))
    return pd.concat(parts, ignore_index=True)


# =============================================================================
# 4. THE CHRONOLOGICAL SPLIT
# =============================================================================
def make_splits(feat):
    """Row positions of train / val / test.

    Split by YEAR. A day is also removed if the SEQ_LEN days ending on it are
    not all in the same split (9 days after each boundary) or not all at the
    same waypoint, so no training day leaks into the first days of val/test.
    """
    yr = feat["date"].dt.year.to_numpy()
    split = np.full(len(feat), "", dtype=object)
    for nm, (a, b) in (("train", C.TRAIN_YEARS), ("val", C.VAL_YEARS),
                       ("test", C.TEST_YEARS)):
        split[(yr >= a) & (yr <= b)] = nm

    n, L = len(feat), C.SEQ_LEN
    wp = pd.factorize(feat["wp_key"], sort=True)[0]
    dn = (feat["date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    pos = np.arange(n)
    start = pos - (L - 1)
    ok = start >= 0
    same_wp, no_gap = np.zeros(n, bool), np.zeros(n, bool)
    same_wp[ok] = wp[start[ok]] == wp[pos[ok]]
    no_gap[ok] = (dn[pos[ok]] - dn[start[ok]]) == (L - 1)
    window_ok = ok & same_wp & no_gap

    code = pd.factorize(pd.Series(split))[0]
    blk = np.lib.stride_tricks.sliding_window_view(code, L)
    pure = np.zeros(n, bool)
    pure[L - 1:] = (blk == blk[:, :1]).all(axis=1)
    usable = pure & window_ok
    return {nm: np.where(usable & (split == nm))[0] for nm in ("train", "val", "test")}


# =============================================================================
# 5. METRICS
# =============================================================================
def metrics(y, p):
    """MAE, RMSE, R2, Bias (prediction - truth) and the largest error."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"n": int(y.size), "MAE": float(np.abs(e).mean()),
            "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": 1.0 - float((e ** 2).sum()) / ss_tot,
            "Bias": float(e.mean()), "MaxError": float(np.abs(e).max())}


def subset_masks(y):
    """All days, Top 5% and Top 2% - chosen by the TRUE wave height."""
    y = np.asarray(y, float)
    out = {}
    for name, q in C.SUBSETS.items():
        thr = -np.inf if q <= 0 else float(np.percentile(y, 100 * q))
        out[name] = (y >= thr, thr)
    return out


def score_table(y, preds):
    """One row per (subset, model): the table of notebooks 2 and 3."""
    rows = []
    masks = subset_masks(y)
    for sub, (m, thr) in masks.items():
        for name, p in preds.items():
            rows.append({"subset": sub, "model": name, **metrics(y[m], p[m])})
    return pd.DataFrame(rows).set_index(["subset", "model"])


# =============================================================================
# 6. THE SAVED MODELS
# =============================================================================
def load_models(kind):
    """The 5 saved boosters of one model: kind 'mean' (first) or 'q80' (tau)."""
    boosters = []
    for s in C.SEEDS:
        b = xgb.Booster()
        b.load_model(C.model_file(kind, s))
        assert list(b.feature_names) == FEATURES, "feature order mismatch"
        boosters.append(b)
    return boosters


def predict(boosters, X):
    """Average of the 5 seeds' predictions."""
    d = xgb.DMatrix(np.asarray(X, dtype=np.float64), feature_names=FEATURES)
    return np.mean([b.predict(d) for b in boosters], axis=0)


# =============================================================================
# 7. CMIP6 BIAS CORRECTION - quantile delta mapping (Cannon et al. 2015)
# =============================================================================
def qdm(obs_hist, mod_hist, mod_x):
    """Additive QDM. Each value keeps its own quantile tau inside mod_x; the
    observed value at tau is used, plus the MODEL's change at that quantile.
    Plain quantile mapping would erase the climate signal; this keeps it."""
    oh, mh, mf = (np.asarray(a, float) for a in (obs_hist, mod_hist, mod_x))
    if len(mf) == 0:
        return mf
    tau = (stats.rankdata(mf, method="average") - 0.5) / len(mf)
    return np.quantile(oh, tau) + (mf - np.quantile(mh, tau))


# =============================================================================
# 8. MAE BY WAVE CLASS, ADDING IT, AND COUNTING STORMS
# =============================================================================
def mae_by_class(truth, pred):
    """MAE inside each class of the TRUE wave height (0-2 m ... 12+ m)."""
    t = pd.DataFrame({"truth": truth, "err": np.abs(np.asarray(truth) - np.asarray(pred))})
    t["class"] = pd.cut(t["truth"], bins=C.CLASS_EDGES, labels=C.CLASS_LABELS, right=False)
    return (t.groupby("class", observed=False)
             .agg(n=("err", "size"), MAE=("err", "mean")).reset_index())


def mae_for(values, mae_table):
    """The MAE of the class each predicted value falls in."""
    inner = C.CLASS_EDGES[1:-1]                    # 2, 3, ..., 12
    i = np.clip(np.digitize(np.asarray(values, float), inner), 0, len(mae_table) - 1)
    return mae_table["MAE"].to_numpy()[i]


def add_mae(values, mae_table):
    """Predicted wave + the MAE of its class (the conservative design value)."""
    return np.asarray(values, float) + mae_for(values, mae_table)


def find_storms(values, bar, gap=C.STORM_GAP_DAYS):
    """Days above `bar`; days at most `gap` days apart are ONE storm."""
    ix = np.flatnonzero(np.asarray(values) > bar)
    if not len(ix):
        return []
    return np.split(ix, np.flatnonzero(np.diff(ix) > gap) + 1)
