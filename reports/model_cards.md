# Model Cards

---

## E3: Global LightGBM Load Forecaster

**Task**: Predict household active power 15 / 30 / 45 / 60 minutes ahead.

**Architecture**: 4 independent LightGBM regressors (one per horizon step).
Both models share the same 80-feature input vector but learn separate
decision trees for each forecast horizon. Average MAE across all 4 steps
is the reported metric.

**Training data**: 55 Korean households, 21-day training window (2016 steps per house),
pooled into a single global dataset (~95k samples).

**Feature set** (80 features):
- 16 active-power lags (15 min to 72 h back)
- 20 rolling statistics (mean/std/min/max at 1h/3h/6h/12h/24h windows)
- 3 EWM features (span 4/24/96 steps)
- 3 difference features (1-step, 4-step, 96-step / 1-day)
- 4 relative-power features (normalised by training-period mean)
- 9 time-of-day / day-of-week encodings (sin/cos + raw)
- 10 house context features (mean power, household size, dwelling type …)
- 14 multivariate features (reactive_power and power_factor lags + rolling means)

**Hyperparameters**:
```
objective: regression_l1 (MAE)
num_leaves: 255
learning_rate: 0.03
feature_fraction: 0.75
bagging_fraction: 0.80
bagging_freq: 5
min_child_samples: 30
lambda_l1: 0.1, lambda_l2: 0.1
n_rounds: 5000, early_stopping: 200
```

**Validation strategy**: Time-based split — train on first 21 days, validate on
days 22–26, test on days 27–31. Splitting by time prevents any future-data leakage.

**Results**: Avg MAE = 103.57 W across 55 houses (test set).
Per-house range: 1.83 W (H036 — nearly constant load) to 316 W (H031 — high-variance).

**Known limitations**:
- Systematically under-predicts peak events (top 20% load). Use Q3 hybrid for peak-aware applications.
- Performance degrades for houses with fewer than 14 days of training data.
- Does not model external covariates (weather, occupancy) — adds ~5 W improvement in principle.

---

## Q3: Hybrid Peak Router

**Task**: Same as E3 but with improved peak-period accuracy via a routing strategy.

**Architecture**: 3 stages
1. E3 base regressor (80 features)
2. Binary peak classifier (LightGBM, 87 features including peak-context)
3. Peak-only regressor (LightGBM, trained exclusively on peak timesteps)

**Routing**: Hard — when classifier probability ≥ 0.6, use peak regressor; else use E3.
Threshold 0.6 chosen by sweeping validation MAE.

**Peak classifier performance**: precision=0.783, recall=0.819, F1=0.801, AUC=0.938.

**Results**: Avg MAE = 106.15 W (+2.6 W vs E3), Peak MAE = 221.75 W (-94 W vs E3),
Peak hit rate = 71.3%.

**Trade-off**: Sacrifices ~2.6 W in average accuracy to gain significant improvement
in peak detection. Appropriate when energy management or grid alerts need peak-aware forecasts.

---

## NILM Refrigerator: log1p LightGBM + Per-house Fine-tuning

**Task**: Estimate refrigerator active power from aggregate main-panel signal (1-Hz).

**Architecture**: Two-phase
1. Global LightGBM (Huber, log1p targets) trained on 70% of houses
2. Per-house fine-tuning: 500 additional boosting rounds on first 2 days of each house

**Why log1p**: The refrigerator's key failure mode is False Positive prediction — the
model predicts ON when the fridge is actually OFF. In log space, OFF values (near 0 W)
are amplified, so the Huber loss penalises OFF mispredictions much more strongly.
This reduced OFF MAE by 39% (val set) and drove the final test MAE from 27.4 W to 16.2 W.

**Feature set**: 87 features (see `src/nilm_features.py` for full list).
Key features: `ap_above_min` (lift above 1-h rolling minimum — captures compressor start),
`ap_ewm_diff` (fast vs slow EWM — detects step changes), `rp_ap_ratio` (reactive/active
ratio fingerprint of inductive compressor load).

**Post-processing**: Median filter (60 s), remove ON segments < 2 min, fill OFF gaps < 60 s.

**Results**: Test MAE = 16.22 W, F1 = 0.856.
Improvement over exp1 baseline: 43% MAE reduction, F1 +0.092.

---

## NILM Rice Cooker: 2-stage Classifier + Relative Regressor

**Task**: Estimate rice cooker active power from aggregate main-panel signal (1-Hz).

**Architecture**: 2-stage
1. Binary LightGBM classifier (ON/OFF, threshold=0.68)
2. Relative-target Huber regressor — predicts y / house_mean_on, rescaled by per-house mean

**Why 2-stage**: Rice cooker power varies enormously across households (100–700 W).
A direct regression regressor cannot generalise because the scale itself varies.
Predicting a relative target (fraction of typical ON power) and rescaling per house
achieves household-adaptive regression without per-house training.

**Adaptive fine-tuning**: Two failure-mode fixes discovered in experiments:
- Fix A: If FT data has zero ON samples → use global ON statistics (house_stats fallback)
- Fix B: If FT data has very few ON samples → relax threshold to global F1 threshold

**Results**: Test MAE ~15.1 W, F1 = 0.650, ON threshold = 0.68.

---

## NILM TV: log1p LightGBM + Per-house Fine-tuning

**Task**: Estimate TV active power from aggregate main-panel signal (1-Hz).

**Architecture**: Same pipeline as refrigerator (log1p + MSE objective + per-house FT),
but ON threshold lowered to 5 W (TV standby power is < 5 W).

**Why MSE not Huber**: TV power is lower and less spiky than the refrigerator.
MSE was more stable during global training and produced more calibrated per-house FT.

**Results**: Test MAE ~31.8 W, F1 = 0.632.

**Limitation**: TV is the hardest appliance. Its power overlaps with many other
devices (phone chargers, lighting, electronics), and its usage pattern is highly
irregular. F1=0.63 reflects the fundamental difficulty of isolating this signal
from the aggregate without a dedicated TV sub-meter for training.
