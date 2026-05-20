"""
Central configuration — paths and hyperparameters.

Copy configs/paths.example.yaml to configs/paths.yaml and fill in
your local DATA_DIR before running any notebook or script.
"""
import os
import yaml

# ── Path resolution ────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_PATHS_FILE = os.path.join(_REPO_ROOT, "configs", "paths.yaml")

def _load_paths() -> dict:
    if not os.path.exists(_PATHS_FILE):
        return {}
    with open(_PATHS_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

_paths = _load_paths()

DATA_DIR   = _paths.get("DATA_DIR",   "")
MODELS_DIR = _paths.get("MODELS_DIR", os.path.join(_REPO_ROOT, "models"))
OUT_DIR    = _paths.get("OUT_DIR",    os.path.join(_REPO_ROOT, "assets"))

# Derived data paths (fill DATA_DIR in paths.yaml)
FORECASTING_H5  = os.path.join(DATA_DIR, "forecasting_house_data.h5")
FRIDGE_H5       = os.path.join(DATA_DIR, "house_data.h5")
RICE_COOKER_H5  = os.path.join(DATA_DIR, "rice_cooker_house_data.h5")
TV_H5           = os.path.join(DATA_DIR, "tv_house_data.h5")

# Derived model paths
FRIDGE_GLOBAL_MODEL = os.path.join(MODELS_DIR, "nilm models", "nilm_fridge_global.txt")
FRIDGE_FT_MODELS    = os.path.join(MODELS_DIR, "nilm models", "nilm_fridge_ft_models.pkl")
FRIDGE_META         = os.path.join(MODELS_DIR, "nilm models", "nilm_fridge_meta.pkl")

RC_CLASSIFIER  = os.path.join(MODELS_DIR, "nilm models", "nilm_rc_classifier.txt")
RC_REGRESSOR   = os.path.join(MODELS_DIR, "nilm models", "nilm_rc_regressor.txt")
RC_FT_MODELS   = os.path.join(MODELS_DIR, "nilm models", "nilm_rc_ft_models.pkl")
RC_META        = os.path.join(MODELS_DIR, "nilm models", "nilm_rc_meta.pkl")
RC_HOUSE_STATS = os.path.join(MODELS_DIR, "nilm models", "nilm_rc_house_stats.json")

TV_GLOBAL_MODEL = os.path.join(MODELS_DIR, "nilm models", "nilm_tv_global.txt")
TV_FT_MODELS    = os.path.join(MODELS_DIR, "nilm models", "nilm_tv_ft_models.pkl")
TV_META         = os.path.join(MODELS_DIR, "nilm models", "nilm_tv_meta.pkl")

FORECASTING_MODELS = os.path.join(MODELS_DIR, "e3_lgb_models.pkl")
HOUSE_CTX          = os.path.join(MODELS_DIR, "house_ctx.pkl")
HYBRID_META        = os.path.join(MODELS_DIR, "e5_hybrid_meta.pkl")

# ── Forecasting constants ──────────────────────────────────────────────────────
STEPS_PER_HOUR = 4          # 15-min resolution
LOOKBACK       = 288        # 72-hour lookback window
HORIZON        = 4          # predict next 4 steps (1 hour)
TRAIN_DAYS     = 21
VAL_DAYS       = 5
TEST_DAYS      = 5
TRAIN_STEPS    = TRAIN_DAYS * 24 * STEPS_PER_HOUR   # 2016
VAL_STEPS      = VAL_DAYS  * 24 * STEPS_PER_HOUR   # 480

COL_NAMES = [
    "active_power", "voltage", "current", "apparent_power",
    "reactive_power", "power_factor", "phase_difference",
]

LAG_STEPS  = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 48, 96, 192, 288]
ROLL_HOURS = [1, 3, 6, 12, 24]
EWM_SPANS  = [4, 24, 96]

LGB_PARAMS_BASE = dict(
    objective="regression_l1",
    metric="mae",
    num_leaves=255,
    learning_rate=0.03,
    feature_fraction=0.75,
    bagging_fraction=0.8,
    bagging_freq=5,
    min_child_samples=30,
    lambda_l1=0.1,
    lambda_l2=0.1,
    verbose=-1,
    n_jobs=-1,
)

# ── NILM constants ─────────────────────────────────────────────────────────────
NILM_FEATURES = [
    "active_power", "voltage", "current", "apparent_power",
    "reactive_power", "power_factor", "phase_difference",
]

FRIDGE_ON_THRESH  = 10    # W
FRIDGE_MAX_POWER  = 350   # W
FRIDGE_FT_DAYS    = 2

RC_ON_THRESH  = 10        # W
RC_MAX_POWER  = 1500      # W
RC_FT_DAYS    = 2

TV_ON_THRESH  = 5         # W — low standby
TV_MAX_POWER  = 500       # W
TV_FT_DAYS    = 2

RANDOM_SEED = 42
