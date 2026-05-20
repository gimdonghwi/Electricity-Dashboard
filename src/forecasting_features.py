"""
Feature engineering for 15-minute aggregate load forecasting.

The final model (E3) uses 80 features per sample built from:
  - Active-power lags at 16 horizons (max 72h back)
  - Rolling mean/std/min/max at 5 window widths
  - Exponential weighted means at 3 spans
  - Difference features (1-step, 4-step, 96-step = 1-day)
  - Relative-power features (normalised by training-period mean)
  - Time-of-day and day-of-week encodings (sin/cos + raw)
  - House context features (10 scalars from metadata)
  - Multivariate electrical features (reactive_power, power_factor lags)

The multi-step (4-step) output structure was discovered during Experiment Round 3
as essential for reaching ~103.5 W MAE — training one model per step (15/30/45/60
min ahead) and averaging the test MAE captures horizon-specific error patterns
that a single-output model cannot.
"""
import numpy as np
import pandas as pd
import gc
from typing import Dict, List, Optional, Tuple

try:
    from .config import (
        LOOKBACK, HORIZON, STEPS_PER_HOUR, TRAIN_STEPS, VAL_STEPS,
        LAG_STEPS, ROLL_HOURS, EWM_SPANS, COL_NAMES,
    )
except ImportError:
    from config import (
        LOOKBACK, HORIZON, STEPS_PER_HOUR, TRAIN_STEPS, VAL_STEPS,
        LAG_STEPS, ROLL_HOURS, EWM_SPANS, COL_NAMES,
    )


def build_features_single_house(
    house: str,
    house_data: Dict,
    house_ctx: Dict,
    use_extra_cols: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Build (X, y) for one house.

    y shape: (N, HORIZON=4) — one column per step ahead.
    X shape: (N, n_features)

    Returns (None, None) if the series is too short.
    """
    d      = house_data[house]
    ap     = d[:, 0].astype(np.float64)
    ctx    = house_ctx[house]
    M      = len(ap)

    if M - LOOKBACK - HORIZON <= 0:
        return None, None

    mean_p = max(ctx["ctx_mean_power"], 1.0)
    ap_s   = pd.Series(ap)

    # Precompute rolling / EWM arrays (avoid recomputing per step)
    roll_cache: Dict[str, np.ndarray] = {}
    for w_h in ROLL_HOURS:
        w = w_h * STEPS_PER_HOUR
        r = ap_s.rolling(w, min_periods=1)
        roll_cache[f"roll_mean_{w_h}h"] = r.mean().values
        roll_cache[f"roll_std_{w_h}h"]  = r.std(ddof=0).fillna(0).values
        roll_cache[f"roll_min_{w_h}h"]  = r.min().values
        roll_cache[f"roll_max_{w_h}h"]  = r.max().values
    ewm_cache = {f"ewm_s{sp}": ap_s.ewm(span=sp, adjust=False).mean().values
                 for sp in EWM_SPANS}

    extra_cache: Dict[str, np.ndarray] = {}
    if use_extra_cols:
        for ci in [4, 5]:   # reactive_power, power_factor
            cn = COL_NAMES[ci]
            s  = pd.Series(d[:, ci].astype(np.float64))
            for lag in [1, 4, 12, 24, 96]:
                extra_cache[f"{cn}_lag{lag}"] = s.shift(lag).fillna(method="bfill").values
            extra_cache[f"{cn}_roll1h"] = s.rolling(4,  min_periods=1).mean().values
            extra_cache[f"{cn}_roll6h"] = s.rolling(24, min_periods=1).mean().values

    feature_rows, target_rows = [], []

    for t in range(LOOKBACK, M - HORIZON):
        f: Dict = {}

        # Active-power lags
        for lag in LAG_STEPS:
            f[f"ap_lag_{lag}"] = ap[t - lag]

        # Rolling features
        for k, v in roll_cache.items():
            f[k] = v[t]
        for k, v in ewm_cache.items():
            f[k] = v[t]

        # Difference features
        f["ap_diff_1"]  = ap[t] - ap[t - 1]
        f["ap_diff_4"]  = ap[t] - ap[t - 4]
        f["ap_diff_96"] = ap[t] - ap[t - 96]

        # Relative power (normalised by training-period mean)
        f["ap_relative"]        = ap[t]       / mean_p
        f["ap_lag1_relative"]   = ap[t - 1]   / mean_p
        f["ap_lag96_relative"]  = ap[t - 96]  / mean_p
        f["ap_lag192_relative"] = ap[t - 192] / mean_p

        # Time features
        sid = t % (24 * STEPS_PER_HOUR)
        hf  = sid / STEPS_PER_HOUR
        dow = (t // (24 * STEPS_PER_HOUR)) % 7
        f["hour_of_day"]  = hf
        f["hour_sin"]     = np.sin(2 * np.pi * hf / 24)
        f["hour_cos"]     = np.cos(2 * np.pi * hf / 24)
        f["hour_sin2"]    = np.sin(4 * np.pi * hf / 24)
        f["hour_cos2"]    = np.cos(4 * np.pi * hf / 24)
        f["dow"]          = float(dow)
        f["dow_sin"]      = np.sin(2 * np.pi * dow / 7)
        f["dow_cos"]      = np.cos(2 * np.pi * dow / 7)
        f["is_weekend"]   = 1.0 if dow >= 5 else 0.0
        f["step_in_week"] = float(t % (7 * 24 * STEPS_PER_HOUR))

        # House context
        f.update(ctx)

        # Multivariate electrical features
        for k, v in extra_cache.items():
            f[k] = v[t]

        feature_rows.append(f)
        target_rows.append(ap[t + 1: t + 1 + HORIZON])

    X = pd.DataFrame(feature_rows).values.astype(np.float32)
    y = np.array(target_rows, dtype=np.float32)   # (N, 4)
    return X, y


def build_global_dataset(
    house_ids: List[str],
    house_data: Dict,
    house_ctx: Dict,
    use_extra_cols: bool = True,
) -> tuple:
    """Concatenate all houses into a single train / val / test dataset.

    Returns:
        X_tr, y_tr, X_vl, y_vl, val_houses,
        X_te, y_te, test_houses
    """
    Xtr, ytr = [], []
    Xvl, yvl, vh = [], [], []
    Xte, yte, th = [], [], []

    for house in house_ids:
        X, y = build_features_single_house(house, house_data, house_ctx, use_extra_cols)
        if X is None:
            continue
        n   = len(X)
        idx = np.arange(LOOKBACK, LOOKBACK + n)
        tr  = idx < TRAIN_STEPS
        vl  = (idx >= TRAIN_STEPS) & (idx < TRAIN_STEPS + VAL_STEPS)
        te  = idx >= TRAIN_STEPS + VAL_STEPS

        if tr.any(): Xtr.append(X[tr]); ytr.append(y[tr])
        if vl.any(): Xvl.append(X[vl]); yvl.append(y[vl]); vh.extend([house] * int(vl.sum()))
        if te.any(): Xte.append(X[te]); yte.append(y[te]); th.extend([house] * int(te.sum()))
        del X, y; gc.collect()

    return (
        np.vstack(Xtr), np.vstack(ytr),
        np.vstack(Xvl), np.vstack(yvl), np.array(vh),
        np.vstack(Xte), np.vstack(yte), np.array(th),
    )


def compute_house_peak_thresholds(
    house_data: Dict,
    house_ids: List[str],
    peak_pct: int = 80,
    train_steps: int = None,
) -> Dict[str, float]:
    """Compute the peak threshold for each house from training-period data only.

    The threshold is the `peak_pct`-th percentile of non-zero active-power values
    during the training window.  Values above this threshold are labelled 'peak'.

    Must be called before add_peak_features() and the result passed in as
    house_peak_thresh.  Computing inside add_peak_features() would require
    passing raw house_data arrays, which blurs the feature-engineering boundary.

    Parameters
    ----------
    house_data   : dict of (T, 7) arrays keyed by house_id
    peak_pct     : percentile to use as the peak boundary (default 80)
    train_steps  : number of steps to use for fitting; uses TRAIN_STEPS from config
                   if None

    Returns
    -------
    dict: house_id -> float threshold in W
    """
    if train_steps is None:
        try:
            from .config import TRAIN_STEPS as _TS
        except ImportError:
            from config import TRAIN_STEPS as _TS
        train_steps = _TS

    thresholds = {}
    for h in house_ids:
        ap_train = house_data[h][:train_steps, 0].astype(np.float64)
        ap_pos   = ap_train[ap_train > 0]
        thresholds[h] = float(np.percentile(ap_pos, peak_pct)) if len(ap_pos) else 0.0
    return thresholds


def add_peak_features(
    X: np.ndarray,
    feature_names: List[str],
    house_ids_per_row: np.ndarray,
    house_peak_thresh: Dict[str, float],
) -> Tuple[np.ndarray, List[str]]:
    """Append peak-context features to an existing feature matrix.

    Peak features added (7 extra columns):
      - ctx_peak_thresh  : per-house peak threshold (W), derived from training percentile
      - ctx_dist_to_peak : ap_lag_1 − peak_thresh  (positive = already above peak)
      - ctx_is_near_peak : 1 if ap_lag_1 > 0.85 × peak_thresh
      - peak_hour_sin/cos, peak_dow_sin/cos : copy of existing time features
                          (let the model re-weight them for peak-period context)

    Call compute_house_peak_thresholds() first to build house_peak_thresh.
    The threshold must be computed from training data only — never from val/test.

    These features correspond to Experiment 4 variant N (MAE=103.53 W).
    """
    peak_feat_names = [
        "ctx_peak_thresh", "ctx_dist_to_peak", "ctx_is_near_peak",
        "peak_hour_sin", "peak_hour_cos", "peak_dow_sin", "peak_dow_cos",
    ]
    extra = np.zeros((len(X), len(peak_feat_names)), dtype=np.float32)

    try:
        lag1_idx     = feature_names.index("ap_lag_1")
        hour_sin_idx = feature_names.index("hour_sin")
        hour_cos_idx = feature_names.index("hour_cos")
        dow_sin_idx  = feature_names.index("dow_sin")
        dow_cos_idx  = feature_names.index("dow_cos")
    except ValueError:
        return X, feature_names

    for h in np.unique(house_ids_per_row):
        mask = house_ids_per_row == h
        # Use pre-computed training-period percentile — not derived from ctx_max_power
        peak_thresh = house_peak_thresh.get(h, 500.0)
        ap_lag1 = X[mask, lag1_idx]
        extra[mask, 0] = peak_thresh
        extra[mask, 1] = ap_lag1 - peak_thresh
        extra[mask, 2] = (ap_lag1 > 0.85 * peak_thresh).astype(np.float32)
        extra[mask, 3] = X[mask, hour_sin_idx]
        extra[mask, 4] = X[mask, hour_cos_idx]
        extra[mask, 5] = X[mask, dow_sin_idx]
        extra[mask, 6] = X[mask, dow_cos_idx]

    return (
        np.hstack([X, extra]),
        feature_names + peak_feat_names,
    )
