"""
Load forecasting model training, evaluation, and hybrid peak routing.

Experiment history (all numbers: 55-house avg test MAE):

  Exp 1 — 4 configs (Global/PerHouse × Univariate/Multivariate)
           Global+univariate won: 128.2 W.  Per-house and multivariate offered
           no consistent benefit at this stage (data too short for per-house).

  Exp 2 — Rich feature engineering (rolling stats, richer lags)
           A2: 118.8 W  — 10 W improvement over Exp 1 baseline.

  Exp 3 — Multi-step output (predict 4 steps, avg MAE) + bias correction discovery
           A3: 103.9 W  — huge jump from richer temporal structure.
           E3: 103.6 W  — +reactive_power / power_factor features (small but consistent).

  Exp 4 — Peak-aware experiments on top of E3
           N (E3 + peak features):        103.5 W ← best raw MAE
           K (asymmetric L1 under-penalty): 427 W ← completely failed
           L (sample weights y^1.5):       134 W, peak_hit 0.68
           M (quantile 0.80 objective):    130 W, peak_hit 0.71

  Exp 5 — 3-stage hybrid routing (peak classifier → route to peak-specialist)
           Q3 (E3 + clf + PeakOnly hard routing):  106.2 W, peak_hit 0.71
           Peak classifier: precision=0.783, recall=0.819, F1=0.801, AUC=0.938

  LSTM   — 4 variants (L1–L4: baseline → BiLSTM + house embedding + multivariate)
           Best: L4 BiLSTM = 107.1 W (9× slower than E3, −4 W vs E3)

Final choice: E3 for MAE, Q3 for peak-aware applications.
"""
import numpy as np
import lightgbm as lgb
from sklearn.metrics import (
    mean_absolute_error, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from typing import Dict, List, Optional, Tuple

try:
    from .config import LGB_PARAMS_BASE, HORIZON, RANDOM_SEED
except ImportError:
    from config import LGB_PARAMS_BASE, HORIZON, RANDOM_SEED


# ── 4-step Model Training ─────────────────────────────────────────────────────

def train_4step_models(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_vl: np.ndarray, y_vl: np.ndarray,
    params: Optional[Dict] = None,
    n_rounds: int = 5000,
    early_stopping: int = 200,
) -> List:
    """Train one LightGBM model per forecast step (15/30/45/60 min ahead).

    Returning separate models per step captures horizon-specific temporal patterns.
    Each model uses the same feature set but a different label column from y.
    """
    if params is None:
        params = LGB_PARAMS_BASE

    models = []
    for step in range(HORIZON):
        ds_tr = lgb.Dataset(X_tr, label=y_tr[:, step], free_raw_data=True)
        ds_vl = lgb.Dataset(X_vl, label=y_vl[:, step], reference=ds_tr,
                            free_raw_data=True)
        m = lgb.train(
            params, ds_tr, num_boost_round=n_rounds,
            valid_sets=[ds_vl], valid_names=["val"],
            callbacks=[
                lgb.early_stopping(early_stopping, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        print(f"    step {step + 1}/4: best_iter={m.best_iteration}", flush=True)
        models.append(m)
    return models


def predict_4step(models: List, X: np.ndarray) -> np.ndarray:
    """Return (N, 4) prediction matrix — one column per step."""
    return np.column_stack([m.predict(X) for m in models])


def evaluate_houses(
    pred: np.ndarray, y: np.ndarray, house_ids: np.ndarray
) -> Tuple[float, Dict]:
    """Compute overall and per-house test MAE from 4-step predictions."""
    pred_clipped = np.clip(pred, 0, None)
    overall_mae = mean_absolute_error(y.flatten(), pred_clipped.flatten())

    house_maes = {}
    for h in np.unique(house_ids):
        mask = house_ids == h
        house_maes[h] = mean_absolute_error(
            y[mask].flatten(), pred_clipped[mask].flatten()
        )
    return overall_mae, house_maes


# ── Peak Classifier ───────────────────────────────────────────────────────────

PEAK_CLF_PARAMS = dict(
    objective="binary", metric="binary_logloss",
    num_leaves=127, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=5,
    min_child_samples=30, lambda_l1=0.1, lambda_l2=0.1,
    verbose=-1, n_jobs=-1,
)


def define_peak_labels(
    y: np.ndarray, peak_pct: int = 80
) -> Tuple[np.ndarray, float]:
    """Label samples in the top (100-peak_pct)% of load as peak=1.

    The threshold is computed from y_train only — never from val or test.
    Peak events represent unusual high-load moments where the base regressor
    systematically under-predicts.
    """
    thresh = float(np.percentile(y.flatten(), peak_pct))
    labels = (y[:, 0] > thresh).astype(np.float32)
    return labels, thresh


def train_peak_classifier(X_tr, y_tr_cls, X_vl, y_vl_cls, n_rounds=3000):
    """Binary classifier to detect upcoming peak load steps."""
    ds_tr = lgb.Dataset(X_tr, label=y_tr_cls, free_raw_data=True)
    ds_vl = lgb.Dataset(X_vl, label=y_vl_cls, reference=ds_tr, free_raw_data=True)
    clf = lgb.train(
        PEAK_CLF_PARAMS, ds_tr, num_boost_round=n_rounds,
        valid_sets=[ds_vl], valid_names=["val"],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    return clf


def evaluate_classifier(clf, X, y_true_cls):
    p_on = clf.predict(X)
    pred_cls = (p_on >= 0.5).astype(int)
    return {
        "precision": round(precision_score(y_true_cls, pred_cls, zero_division=0), 4),
        "recall":    round(recall_score(y_true_cls, pred_cls, zero_division=0), 4),
        "f1":        round(f1_score(y_true_cls, pred_cls, zero_division=0), 4),
        "auc":       round(roc_auc_score(y_true_cls, p_on), 4),
    }


# ── Hybrid Routing (Experiment 5) ─────────────────────────────────────────────

def sweep_threshold_on_val(
    base_pred_vl, peak_pred_vl, y_vl, clf_proba_vl,
    thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
) -> Tuple[float, List]:
    """Find the routing threshold that minimises val MAE.

    Returns (best_threshold, sweep_log).
    """
    log = []
    best_thr, best_mae = thresholds[0], float("inf")
    for thr in thresholds:
        route_to_peak = clf_proba_vl >= thr
        pred = np.where(route_to_peak[:, None], peak_pred_vl, base_pred_vl)
        mae  = mean_absolute_error(y_vl.flatten(), np.clip(pred, 0, None).flatten())
        log.append((thr, round(mae, 2)))
        if mae < best_mae:
            best_mae, best_thr = mae, thr
    return best_thr, log


def hybrid_predict(
    base_pred: np.ndarray,
    peak_pred: np.ndarray,
    clf_proba: np.ndarray,
    threshold: float,
    routing: str = "hard",
) -> np.ndarray:
    """Route predictions from base vs peak model.

    routing='hard':  use peak_pred when p_peak >= threshold, else base_pred
    routing='soft':  weighted blend (1-p)*base + p*peak
    """
    if routing == "hard":
        mask = (clf_proba >= threshold)[:, None]
        return np.where(mask, peak_pred, base_pred)
    else:
        w = clf_proba[:, None]
        return (1 - w) * base_pred + w * peak_pred


def compute_peak_metrics(pred, y, peak_thresh: float):
    """Report MAE split into peak and non-peak intervals."""
    pred_c = np.clip(pred, 0, None)
    is_peak = y[:, 0] > peak_thresh
    return {
        "overall_mae": round(mean_absolute_error(y.flatten(), pred_c.flatten()), 2),
        "peak_mae":    round(mean_absolute_error(y[is_peak].flatten(), pred_c[is_peak].flatten()), 2)
                       if is_peak.any() else None,
        "nonpeak_mae": round(mean_absolute_error(y[~is_peak].flatten(), pred_c[~is_peak].flatten()), 2)
                       if (~is_peak).any() else None,
        "peak_hit":    round(float((pred_c[is_peak, 0] > peak_thresh).mean()), 4)
                       if is_peak.any() else None,
    }
