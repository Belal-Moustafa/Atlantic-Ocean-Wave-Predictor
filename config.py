"""
config.py - every setting the notebooks share, written once.

If a number is used by more than one notebook it lives here, so the notebooks
can never disagree with each other.
"""
from pathlib import Path

# -----------------------------------------------------------------------------
# Folders
# -----------------------------------------------------------------------------
# The repository root is the folder this file sits in.
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"                 # NOT on GitHub (too large) - see README
ERA5_DIR = DATA_DIR / "era5_raw"         # 13 ERA5 point time series (.nc, zipped)
CMIP6_DIR = DATA_DIR / "cmip6"           # 3 CMIP6 csv files
WORK_DIR = DATA_DIR / "work"             # tables the notebooks build and reuse

MODEL_DIR = ROOT / "models"              # the 10 trained XGBoost models
OUT_DIR = ROOT / "outputs"               # tables, figures and the Excel file
FIG_DIR = OUT_DIR / "figures"

for _d in (ERA5_DIR, CMIP6_DIR, WORK_DIR, OUT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# The 13 waypoints on 4 North Atlantic routes
# -----------------------------------------------------------------------------
# A waypoint is identified by "route | waypoint", never by its name alone,
# because "New York Approach" appears on two routes at two positions.
ROUTES = {
    "Lisbon_to_NewYork": [
        ("Lisbon Approach", 38.7, -9.5),
        ("Mid Atlantic 42N", 42.0, -40.0),
        ("New York Approach", 40.3, -72.0),
    ],
    "Lisbon_to_Hamburg": [
        ("Bay of Biscay", 45.5, -9.0),
        ("Western Approaches", 48.5, -7.0),
        ("German Bight", 54.5, 6.0),
    ],
    "NewYork_to_Rotterdam": [
        ("New York Approach", 41.0, -70.0),
        ("NW Atlantic 48N", 48.0, -45.0),
        ("NE Atlantic 50N", 50.5, -20.0),
        ("Channel Approach", 51.3, 2.0),
    ],
    "Halifax_to_Liverpool": [
        ("Halifax Approach", 44.0, -60.0),
        ("Grand Banks East", 51.0, -40.0),
        ("Mid Atlantic 55N", 55.0, -25.0),
    ],
}
WAYPOINTS = [
    {"route": r, "waypoint": n, "lat": la, "lon": lo, "wp_key": f"{r} | {n}"}
    for r, pts in ROUTES.items() for (n, la, lo) in pts
]

# -----------------------------------------------------------------------------
# Data rules
# -----------------------------------------------------------------------------
ERA5_START, ERA5_END = "1979-01-01", "2024-12-31"
TARGET = "hs_max"            # daily MAXIMUM of the hourly significant wave height
MIN_HOURS_PER_DAY = 20       # a day with fewer valid hours becomes NaN

# Chronological split - never random (a random split puts one storm in both sets)
TRAIN_YEARS = (1979, 2010)
VAL_YEARS = (2011, 2017)
TEST_YEARS = (2018, 2024)

# Feature settings
LAG_DAYS = (1, 2, 3, 5)
ROLL_WINDOWS = (2, 3, 5, 10)
SEQ_LEN = 10                 # days removed after each split boundary (see notebook 1)

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
SEEDS = (18, 19, 20, 21, 22)          # 5 seeds per model, predictions averaged
TAU = 0.80                            # the quantile of the second model
FIRST_MODEL = "first model"           # XGBoost, squared error (the mean)
TAU_MODEL = "tau model"               # XGBoost, quantile loss at tau = 0.80

# Same settings the saved models were trained with (only used to re-train).
XGB_PARAMS = {
    "tree_method": "hist", "max_depth": 8, "eta": 0.03,
    "subsample": 0.8, "colsample_bytree": 0.8,
    "min_child_weight": 20.0, "reg_lambda": 1.0, "verbosity": 0,
}
NUM_ROUNDS, PATIENCE = 4000, 100

def model_file(kind, seed):
    """File name of one saved model: kind is 'mean' or 'q80'."""
    return MODEL_DIR / f"xgb_step21_{kind}_seed{seed}.json"

# -----------------------------------------------------------------------------
# Evaluation and projection
# -----------------------------------------------------------------------------
SUBSETS = {"All": 0.0, "Top 5%": 0.95, "Top 2%": 0.98}   # chosen by the TRUE wave

# Wave-height classes used for "MAE by how big the wave was"
CLASS_EDGES = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, float("inf")]
CLASS_LABELS = ["0-2 m", "2-3 m", "3-4 m", "4-5 m", "5-6 m", "6-7 m", "7-8 m",
                "8-9 m", "9-10 m", "10-11 m", "11-12 m", "12+ m"]

CMIP6_MODEL, CMIP6_MEMBER = "MPI-ESM1-2-LR", "r10i1p1f1"
SCENARIOS = ("historical", "ssp245", "ssp585")
QDM_YEARS = (1979, 2014)              # years used to fit the bias correction
STORM_GAP_DAYS = 3                    # peaks closer than this are the same storm
