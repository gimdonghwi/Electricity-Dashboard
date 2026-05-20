"""
Data loading and preprocessing helpers.

The raw dataset lives in HDF5 files (one per task):
  - forecasting_house_data.h5  : 15-min aggregate readings (55 houses, 7 channels)
  - house_data.h5              : 1-Hz readings with fridge sub-meter
  - rice_cooker_house_data.h5  : 1-Hz readings with rice-cooker sub-meter
  - tv_house_data.h5           : 1-Hz readings with TV sub-meter

Each house group stores:
  - main_15min  : (T, 7) float32  — for forecasting HDF5
  - main        : (T, 7) float32  — for NILM HDF5 (1-Hz)
  - fridge/rice_cooker/tv : (T,) float32 — sub-meter target
  - attrs: mean_power, max_power, n_days, n_appliances,
           house_type, residential_type, residential_area,
           temperature, humidity
"""
import h5py
import numpy as np
from typing import Dict, List, Tuple

try:
    from .config import (
        TRAIN_STEPS, VAL_STEPS, LOOKBACK, COL_NAMES,
        TRAIN_DAYS, VAL_DAYS, STEPS_PER_HOUR,
    )
except ImportError:
    from config import (  # fallback when src/ is on sys.path directly
        TRAIN_STEPS, VAL_STEPS, LOOKBACK, COL_NAMES,
        TRAIN_DAYS, VAL_DAYS, STEPS_PER_HOUR,
    )


# ── HDF5 Loaders ──────────────────────────────────────────────────────────────

def load_forecasting_data(path: str) -> Tuple[List[str], Dict, Dict]:
    """Load 15-min aggregate data for forecasting."""
    house_data, house_attrs = {}, {}
    with h5py.File(path, "r") as f:
        house_ids = sorted(f.keys())
        for h in house_ids:
            grp = f[h]
            house_data[h] = grp["main_15min"][:]           # (T, 7)
            house_attrs[h] = {
                "mean_power":       float(grp.attrs.get("mean_power", 0)),
                "max_power":        float(grp.attrs.get("max_power", 0)),
                "temperature":      float(grp.attrs.get("temperature", 0)),
                "humidity":         float(grp.attrs.get("humidity", 0)),
                "n_appliances":     int(grp.attrs.get("n_appliances", 0)),
                "house_type":       str(grp.attrs.get("house_type", "")),
                "residential_type": str(grp.attrs.get("residential_type", "")),
                "residential_area": str(grp.attrs.get("residential_area", "")),
                "n_days":           int(grp.attrs.get("n_days", 31)),
            }
    return house_ids, house_data, house_attrs


def load_nilm_data(path: str, target_key: str) -> Tuple[List[str], Dict]:
    """Load 1-Hz sub-metered data for a single appliance.

    target_key: one of 'fridge', 'rice_cooker', 'tv'
    Returns house_ids and a dict {house: {'main': array, target_key: array, 'n_days': int}}
    """
    house_data = {}
    with h5py.File(path, "r") as f:
        house_ids = sorted(f.keys())
        for h in house_ids:
            grp = f[h]
            house_data[h] = {
                "main":       grp["main"][:],
                target_key:   grp[target_key][:],
                "n_days":     int(grp.attrs.get("n_days", 31)),
            }
    return house_ids, house_data


# ── Train / Val / Test Splitting ───────────────────────────────────────────────

def time_split(total_len: int, train_steps: int = TRAIN_STEPS,
               val_steps: int = VAL_STEPS) -> Tuple[range, range, range]:
    """Return index ranges for train / val / test slices."""
    tr = range(0, train_steps)
    vl = range(train_steps, train_steps + val_steps)
    te = range(train_steps + val_steps, total_len)
    return tr, vl, te


# ── House context encoding ─────────────────────────────────────────────────────

def encode_house_context(attrs: Dict) -> Dict:
    """Convert raw HDF5 attributes into numeric context features.

    These are appended to every forecasting feature vector so that a single
    global model can condition on household metadata without per-house models.
    """
    rtype = attrs.get("residential_type", "")
    atype = attrs.get("residential_area", "")
    htype = attrs.get("house_type", "")
    return {
        "ctx_mean_power":     float(attrs.get("mean_power", 0)),
        "ctx_max_power":      float(attrs.get("max_power", 0)),
        "ctx_temperature":    float(attrs.get("temperature", 0)),
        "ctx_humidity":       float(attrs.get("humidity", 0)),
        "ctx_n_appliances":   float(attrs.get("n_appliances", 0)),
        "ctx_household_size": float({"1인 가구": 1, "2~3인 가구": 2, "4인 이상 가구": 3}.get(htype, 2)),
        "ctx_is_apartment":   1.0 if "아파트" in rtype else 0.0,
        "ctx_is_villa":       1.0 if ("다세대" in rtype or "빌라" in rtype) else 0.0,
        "ctx_is_house":       1.0 if ("단독" in rtype or "주택" in rtype) else 0.0,
        "ctx_area_small":     1.0 if "미만" in atype else 0.0,
    }


def recompute_ctx_from_train(house_data: Dict, house_attrs: Dict,
                              house_ids: List[str]) -> Dict:
    """Recompute mean/max power from training period only to prevent leakage.

    This is critical for peak-detection experiments: if you compute mean_power
    over the full series it leaks test-period statistics into the feature.
    """
    ctx = {}
    for h in house_ids:
        ap_tr = house_data[h][:TRAIN_STEPS, 0].astype(np.float64)
        ap_tr = ap_tr[ap_tr > 0]
        attrs = dict(house_attrs[h])
        attrs["mean_power"] = float(np.mean(ap_tr)) if len(ap_tr) else 0.0
        attrs["max_power"]  = float(np.max(ap_tr))  if len(ap_tr) else 0.0
        ctx[h] = encode_house_context(attrs)
    return ctx
