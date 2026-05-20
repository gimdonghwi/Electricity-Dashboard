"""
NILM feature extraction — shared by refrigerator, rice cooker, and TV models.

All three appliances share the same 87-feature set built from the 7-channel
1-Hz main-panel signal. The key insight is that appliance-specific signals
leave characteristic fingerprints in the aggregate:

  - Refrigerator: periodic ON/OFF compressor cycles (~2-10 min),
    visible as slow rolling-mean departures and positive ap_above_min spikes.
  - Rice cooker:  large step-change ON (300-700 W) followed by sustained
    plateau, visible in ap_diff300 and high roll_range.
  - TV:           low-power (~50-200 W) gradual turn-on, almost purely
    identified by reactive-power signature and time-of-day.

Features are grouped into:
  1. Raw channels (7)              — direct sensor readings
  2. Active-power lags (10)        — short-term memory
  3. Rolling statistics (28)       — mean / std / range / min at multiple scales
  4. Reactive-power / PF / phase stats (18) — electrical fingerprint
  5. Ratio / z-score features (6)  — normalised deviation from recent baseline
  6. Differenced features (7)      — edge / transition detection
  7. EWM features (3)              — exponential smoothing

Total: 87 features (variable names match lgb feature_name saved in meta.pkl)
"""
import numpy as np
import pandas as pd
from typing import Dict


def extract_features_v3(main_multi: np.ndarray) -> pd.DataFrame:
    """Build the 87-column NILM feature matrix from 1-Hz 7-channel data.

    Parameters
    ----------
    main_multi : (T, 7) float array
        Columns: active_power, voltage, current, apparent_power,
                 reactive_power, power_factor, phase_difference

    Returns
    -------
    pd.DataFrame of shape (T, 87)
    """
    FEATURES = [
        "active_power", "voltage", "current", "apparent_power",
        "reactive_power", "power_factor", "phase_difference",
    ]
    feats: Dict[str, np.ndarray] = {}

    # 1. Raw channels
    for i, name in enumerate(FEATURES):
        feats[name] = main_multi[:, i].astype(np.float32)

    ap  = pd.Series(main_multi[:, 0].astype(np.float64))
    rp  = pd.Series(main_multi[:, 4].astype(np.float64))
    pf  = pd.Series(main_multi[:, 5].astype(np.float64))
    phd = pd.Series(main_multi[:, 6].astype(np.float64))

    # 2. Active-power lags (10 features)
    for lag in [1, 2, 5, 10, 30, 60, 120, 300, 600, 1800]:
        feats[f"ap_lag_{lag}"] = ap.shift(lag).bfill().astype(np.float32).values

    # 3. Rolling statistics for active power (4 stats × 7 windows = 28)
    for w in [10, 30, 60, 300, 600, 1800, 3600]:
        r = ap.rolling(w, min_periods=1)
        feats[f"ap_mean_{w}"]  = r.mean().astype(np.float32).values
        feats[f"ap_std_{w}"]   = r.std(ddof=0).fillna(0).astype(np.float32).values
        feats[f"ap_range_{w}"] = (r.max() - r.min()).astype(np.float32).values
        feats[f"ap_min_{w}"]   = r.min().astype(np.float32).values
    # Long-horizon mean + min (2 windows × 2 stats = 4)
    for w in [7200, 14400]:
        r = ap.rolling(w, min_periods=1)
        feats[f"ap_mean_{w}"] = r.mean().astype(np.float32).values
        feats[f"ap_min_{w}"]  = r.min().astype(np.float32).values

    # 4. Reactive power / PF / phase stats (18 features)
    for w in [10, 30, 60, 300, 600]:
        r = rp.rolling(w, min_periods=1)
        feats[f"rp_mean_{w}"] = r.mean().astype(np.float32).values
        feats[f"rp_std_{w}"]  = r.std(ddof=0).fillna(0).astype(np.float32).values
    for w in [10, 60, 300]:
        r = pf.rolling(w, min_periods=1)
        feats[f"pf_mean_{w}"] = r.mean().astype(np.float32).values
        feats[f"pf_std_{w}"]  = r.std(ddof=0).fillna(0).astype(np.float32).values
    for w in [10, 60]:
        r = phd.rolling(w, min_periods=1)
        feats[f"pd_mean_{w}"] = r.mean().astype(np.float32).values
        feats[f"pd_std_{w}"]  = r.std(ddof=0).fillna(0).astype(np.float32).values

    # 5. Ratio / z-score relative to recent baseline (6 features)
    m1h  = ap.rolling(3600, min_periods=1).mean()
    s1h  = ap.rolling(3600, min_periods=1).std(ddof=0).fillna(1).clip(lower=0.1)
    m10m = ap.rolling(600,  min_periods=1).mean()
    m5m  = ap.rolling(300,  min_periods=1).mean()
    mn1h = ap.rolling(3600, min_periods=1).min()
    mn2h = ap.rolling(7200, min_periods=1).min()

    feats["ap_ratio_1h"]     = (ap / m1h.clip(lower=1)).astype(np.float32).values
    feats["ap_zscore_1h"]    = ((ap - m1h) / s1h).astype(np.float32).values
    feats["ap_ratio_10m"]    = (ap / m10m.clip(lower=1)).astype(np.float32).values
    feats["ap_ratio_5m"]     = (ap / m5m.clip(lower=1)).astype(np.float32).values
    feats["ap_above_min"]    = (ap - mn1h).astype(np.float32).values
    feats["ap_above_min_2h"] = (ap - mn2h).astype(np.float32).values

    # 6. Differenced features — edge/transition detection (7 features)
    d1 = ap.diff().fillna(0).astype(np.float32)
    feats["ap_diff1"]     = d1.values
    feats["ap_abs_diff1"] = d1.abs().values
    feats["ap_diff2"]     = d1.diff().fillna(0).astype(np.float32).values
    feats["ap_diff5"]     = ap.diff(5).fillna(0).astype(np.float32).values
    feats["ap_diff30"]    = ap.diff(30).fillna(0).astype(np.float32).values
    feats["ap_diff60"]    = ap.diff(60).fillna(0).astype(np.float32).values
    feats["ap_diff300"]   = ap.diff(300).fillna(0).astype(np.float32).values

    # 7. EWM + cross-signal (3 features)
    feats["ap_ewm_fast"] = ap.ewm(span=30,  adjust=False).mean().astype(np.float32).values
    feats["ap_ewm_slow"] = ap.ewm(span=600, adjust=False).mean().astype(np.float32).values
    feats["ap_ewm_diff"] = feats["ap_ewm_fast"] - feats["ap_ewm_slow"]
    feats["rp_ap_ratio"] = (rp / (ap.clip(lower=0.1) + 1)).astype(np.float32).values
    feats["rp_diff30"]   = rp.diff(30).fillna(0).astype(np.float32).values

    return pd.DataFrame(feats)


def build_dataset_stratified(
    house_list, house_data: Dict, target_key: str,
    n_sample: int = 100_000, seed: int = 42,
    on_thresh: float = 10.0,
) -> tuple:
    """Build train/val arrays with balanced ON/OFF sampling.

    Stratified sampling preserves the real ON-ratio while capping total samples
    per house so that high-usage households don't dominate training.

    Returns (X, y) as float32 arrays.
    """
    from tqdm import tqdm
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    for house in tqdm(house_list, desc="  extracting features"):
        d = house_data[house]
        X = extract_features_v3(d["main"])
        y = d[target_key].astype(np.float32)
        n = len(y)

        if n_sample and n > n_sample:
            on_idx  = np.where(y > on_thresh)[0]
            off_idx = np.where(y <= on_thresh)[0]
            on_ratio = len(on_idx) / n
            n_on  = min(int(n_sample * on_ratio), len(on_idx))
            n_off = min(n_sample - n_on, len(off_idx))
            idx = np.sort(np.concatenate([
                rng.choice(on_idx,  n_on,  replace=False),
                rng.choice(off_idx, n_off, replace=False),
            ]))
            X_list.append(X.iloc[idx].values)
            y_list.append(y[idx])
        else:
            X_list.append(X.values)
            y_list.append(y)
        del X

    return (
        np.concatenate(X_list).astype(np.float32),
        np.concatenate(y_list).astype(np.float32),
    )
