"""
NILM model training, fine-tuning, post-processing, and inference.

Three appliances are supported, each with a slightly different pipeline:

Refrigerator  — log1p global LightGBM (Huber) + per-house FT
Rice cooker   — 2-stage: binary classifier + relative-target Huber regressor + adaptive FT
TV            — log1p global LightGBM (MSE) + per-house FT

All three use the same 87-feature extractor from nilm_features.py.
Post-processing removes physically implausible predictions (too-short
ON/OFF segments, spikes beyond appliance max power).
"""
import os
import pickle
import numpy as np
import scipy.ndimage
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, f1_score

try:
    from .nilm_features import extract_features_v3, build_dataset_stratified
    from .config import (
        FRIDGE_ON_THRESH, FRIDGE_MAX_POWER, FRIDGE_FT_DAYS,
        RC_ON_THRESH, RC_MAX_POWER, RC_FT_DAYS,
        TV_ON_THRESH, TV_MAX_POWER, TV_FT_DAYS,
    )
except ImportError:
    from nilm_features import extract_features_v3, build_dataset_stratified
    from config import (
        FRIDGE_ON_THRESH, FRIDGE_MAX_POWER, FRIDGE_FT_DAYS,
        RC_ON_THRESH, RC_MAX_POWER, RC_FT_DAYS,
        TV_ON_THRESH, TV_MAX_POWER, TV_FT_DAYS,
    )


# ── Post-processing ────────────────────────────────────────────────────────────

def _get_segments(mask: np.ndarray, value: bool) -> list:
    segs, in_seg, start = [], False, 0
    for i, v in enumerate(mask):
        if v == value and not in_seg:
            start, in_seg = i, True
        elif v != value and in_seg:
            segs.append((start, i))
            in_seg = False
    if in_seg:
        segs.append((start, len(mask)))
    return segs


def postprocess_predictions(
    y_pred: np.ndarray,
    max_power: float,
    on_thresh: float = 10.0,
    smooth_window: int = 60,
    min_on_sec: int = 120,
    min_off_sec: int = 60,
) -> np.ndarray:
    """Clip, smooth, and remove implausibly short ON/OFF segments.

    1. Hard-clip to [0, max_power].
    2. Median filter (smooth_window seconds at 1 Hz).
    3. Remove ON segments shorter than min_on_sec.
    4. Fill OFF gaps shorter than min_off_sec between two ON segments.
    """
    y = np.clip(y_pred, 0, max_power).astype(np.float64)
    if smooth_window > 1:
        y = scipy.ndimage.median_filter(y, size=smooth_window)

    on_mask = y > on_thresh
    for s, e in _get_segments(on_mask, True):
        if (e - s) < min_on_sec:
            y[s:e] = 0.0

    on_mask = y > on_thresh
    for s, e in _get_segments(on_mask, False):
        if (e - s) < min_off_sec and s > 0 and e < len(y):
            if y[s - 1] > on_thresh and y[e] > on_thresh:
                y[s:e] = (y[s - 1] + y[e]) / 2.0

    return y.astype(np.float32)


# ── Shared training helpers ────────────────────────────────────────────────────

def search_on_threshold(
    y_pred_pp: np.ndarray, y_true: np.ndarray,
    on_thresh_true: float,
    search_range=(5.0, 60.0, 2.5),
) -> tuple:
    """Grid-search the classification threshold that maximises F1."""
    y_cls = (y_true > on_thresh_true).astype(int)
    best_f1, best_t = 0.0, on_thresh_true
    for t in np.arange(*search_range):
        f1 = f1_score(y_cls, y_pred_pp > t, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


# ── Refrigerator Pipeline ──────────────────────────────────────────────────────

FRIDGE_LGB_PARAMS = dict(
    objective="huber", alpha=0.9, metric="mae",
    num_leaves=511, learning_rate=0.02,
    feature_fraction=0.75, bagging_fraction=0.85, bagging_freq=5,
    min_child_samples=30, lambda_l1=0.1, lambda_l2=0.1,
    min_gain_to_split=0.003, verbose=-1, n_jobs=-1,
)

FRIDGE_FT_PARAMS = dict(
    objective="huber", alpha=0.9, metric="mae",
    num_leaves=127, learning_rate=0.005,
    feature_fraction=0.75, bagging_fraction=0.85, bagging_freq=5,
    min_child_samples=50, lambda_l1=0.5, lambda_l2=0.5,
    min_gain_to_split=0.01, verbose=-1, n_jobs=-1,
)

PP_FRIDGE = dict(smooth_window=60, min_on_sec=120, min_off_sec=60)


def train_fridge_global(X_train, y_train, X_val, y_val, feature_names):
    """Train the global refrigerator model with log1p-transformed targets."""
    y_tr_log  = np.log1p(np.clip(y_train, 0, None)).astype(np.float32)
    y_vl_log  = np.log1p(np.clip(y_val,   0, None)).astype(np.float32)

    ds_tr = lgb.Dataset(X_train, label=y_tr_log, feature_name=feature_names)
    ds_vl = lgb.Dataset(X_val,   label=y_vl_log, reference=ds_tr)

    model = lgb.train(
        FRIDGE_LGB_PARAMS, ds_tr, num_boost_round=5000,
        valid_sets=[ds_vl], valid_names=["val"],
        callbacks=[lgb.early_stopping(60, verbose=True), lgb.log_evaluation(500)],
    )
    return model


def finetune_fridge(global_model, X_ft, y_ft, feature_names, n_rounds=500):
    """Adapt the global model to a specific household using first 2 days of data."""
    y_ft_log = np.log1p(np.clip(y_ft, 0, None)).astype(np.float32)
    ds = lgb.Dataset(X_ft, label=y_ft_log, feature_name=feature_names)
    ft_model = lgb.train(FRIDGE_FT_PARAMS, ds, num_boost_round=n_rounds,
                         init_model=global_model)
    return ft_model


def predict_fridge(model, X, on_thresh=FRIDGE_ON_THRESH, **pp_kwargs):
    """Predict, expm1-invert, and post-process refrigerator power."""
    raw = np.clip(np.expm1(model.predict(X)), 0, None).astype(np.float32)
    return postprocess_predictions(raw, FRIDGE_MAX_POWER, on_thresh, **pp_kwargs)


# ── Rice Cooker Pipeline ───────────────────────────────────────────────────────

RC_CLF_PARAMS = dict(
    objective="binary", metric="binary_logloss",
    num_leaves=255, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=5,
    min_child_samples=30, lambda_l1=0.1, lambda_l2=0.1,
    verbose=-1, n_jobs=-1,
)

RC_REG_PARAMS = dict(
    objective="huber", alpha=0.9, metric="mae",
    num_leaves=255, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=5,
    min_child_samples=30, lambda_l1=0.1, lambda_l2=0.1,
    verbose=-1, n_jobs=-1,
)

PP_RC = dict(cls_thresh=0.68, smooth_window=1, min_on_sec=0, min_off_sec=0)


def train_rc_two_stage(X_train, y_train, X_val, y_val, feature_names,
                       house_stats: dict):
    """Train binary classifier + relative-target Huber regressor for rice cooker.

    The regressor predicts y / house_mean_on (a relative target) to account
    for the wide variation in rice cooker wattage across households (100–700 W).
    """
    y_tr_cls = (y_train > RC_ON_THRESH).astype(np.float32)
    y_vl_cls = (y_val   > RC_ON_THRESH).astype(np.float32)

    # Classifier
    ds_tr = lgb.Dataset(X_train, label=y_tr_cls, feature_name=feature_names)
    ds_vl = lgb.Dataset(X_val,   label=y_vl_cls, reference=ds_tr)
    clf = lgb.train(RC_CLF_PARAMS, ds_tr, num_boost_round=3000,
                    valid_sets=[ds_vl], valid_names=["val"],
                    callbacks=[lgb.early_stopping(60, verbose=True),
                               lgb.log_evaluation(500)])

    # Relative regression target (normalise by household mean ON power)
    global_mean_on = house_stats.get("house_mean_on", 100.0)
    y_tr_rel = (y_train / max(global_mean_on, 1.0)).astype(np.float32)
    y_vl_rel = (y_val   / max(global_mean_on, 1.0)).astype(np.float32)

    ds_tr2 = lgb.Dataset(X_train, label=y_tr_rel, feature_name=feature_names)
    ds_vl2 = lgb.Dataset(X_val,   label=y_vl_rel, reference=ds_tr2)
    reg = lgb.train(RC_REG_PARAMS, ds_tr2, num_boost_round=3000,
                    valid_sets=[ds_vl2], valid_names=["val"],
                    callbacks=[lgb.early_stopping(60, verbose=True),
                               lgb.log_evaluation(500)])

    return clf, reg


def predict_rc(clf, reg, X, house_stats: dict, cls_thresh=0.68):
    """2-stage inference: classify ON/OFF, then scale regressor output."""
    p_on = clf.predict(X)
    rel  = np.clip(reg.predict(X), 0, None)
    mean_on = house_stats.get("house_mean_on", 100.0)
    y_abs = rel * mean_on
    y_abs[p_on < cls_thresh] = 0.0
    return np.clip(y_abs, 0, RC_MAX_POWER).astype(np.float32)


# ── TV Pipeline ───────────────────────────────────────────────────────────────

TV_LGB_PARAMS = dict(
    objective="mse", metric="mse",
    num_leaves=255, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=5,
    min_child_samples=30, lambda_l1=0.1, lambda_l2=0.1,
    verbose=-1, n_jobs=-1,
)

TV_FT_PARAMS = dict(
    objective="mse", metric="mse",
    num_leaves=127, learning_rate=0.005,
    feature_fraction=0.75, bagging_fraction=0.85, bagging_freq=5,
    min_child_samples=50, lambda_l1=0.5, lambda_l2=0.5,
    verbose=-1, n_jobs=-1,
)

PP_TV = dict(smooth_window=30, min_on_sec=10, min_off_sec=5)


def train_tv_global(X_train, y_train, X_val, y_val, feature_names):
    """Train global TV model with log1p-transformed targets (MSE objective)."""
    y_tr_log = np.log1p(np.clip(y_train, 0, None)).astype(np.float32)
    y_vl_log = np.log1p(np.clip(y_val,   0, None)).astype(np.float32)

    ds_tr = lgb.Dataset(X_train, label=y_tr_log, feature_name=feature_names)
    ds_vl = lgb.Dataset(X_val,   label=y_vl_log, reference=ds_tr)

    model = lgb.train(
        TV_LGB_PARAMS, ds_tr, num_boost_round=5000,
        valid_sets=[ds_vl], valid_names=["val"],
        callbacks=[lgb.early_stopping(60, verbose=True), lgb.log_evaluation(500)],
    )
    return model


def predict_tv(model, X, on_thresh=TV_ON_THRESH, **pp_kwargs):
    raw = np.clip(np.expm1(model.predict(X)), 0, None).astype(np.float32)
    return postprocess_predictions(raw, TV_MAX_POWER, on_thresh, **pp_kwargs)
