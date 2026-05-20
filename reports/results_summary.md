# Results Summary

All numbers verified from artifact JSON files in the raw workspace.
Sources are cited per section.

---

## Load Forecasting (55 Households, 15-min Resolution)

**Source**: `MAIN ELECTRICTY EXPERIMENT/results.json` through `results5.json`,
`results_lstm.json`

### Experiment 1 — Global vs Per-house × Univariate vs Multivariate

| Experiment | Avg MAE (W) | Median MAE (W) | P75 MAE (W) | Elapsed (s) |
|---|---:|---:|---:|---:|
| A: Global + univariate | 128.21 | 114.69 | 166.91 | 11.8 |
| B: Per-house + univariate | 130.57 | 126.02 | 154.74 | 42.7 |
| C: Global + multivariate | 127.72 | 114.15 | 164.76 | 16.7 |
| D: Per-house + multivariate | 129.67 | 124.36 | 156.40 | 66.0 |

**Winner**: A (Global + univariate) by average MAE.

---

### Experiment 2 — Rich Feature Engineering

| Experiment | Avg MAE (W) | Features | Best iter |
|---|---:|---:|---:|
| A2: Baseline replication | 118.78 | 66 | 1350 |
| E: + Multivariate cols | 118.40 | 80 | 1727 |
| F: + Rich time features | 119.11 | 71 | 1292 |
| G: Multi + Rich time | 118.90 | 85 | 2131 |

---

### Experiment 3 — Multi-step Output (Full Baseline Replication)

| Experiment | MAE (W) | Features |
|---|---:|---:|
| A3: Full baseline replication | 103.90 | 66 |
| E3: + reactive_power + power_factor | **103.57** | 80 |

---

### Experiment 4 — Peak-aware Modifications (on top of E3)

| Experiment | Avg MAE (W) | Peak MAE (W) | Peak hit |
|---|---:|---:|---:|
| E3 (baseline) | 103.57 | 316.19 | 0.556 |
| K: Asymmetric L1 (under-penalty ×2) | 427.67 | 971.33 | 0.0 |
| L: Sample weights y^1.5 | 134.24 | 274.76 | 0.682 |
| M: Quantile 0.80 objective | 130.14 | 281.75 | 0.712 |
| N: E3 + Peak features | **103.53** | 316.48 | 0.555 |
| P: Blend (E3×0.4 + M×0.6) | 114.24 | 285.37 | 0.658 |

---

### Experiment 5 — 3-stage Hybrid Peak Routing

Peak classifier metrics: precision=0.783, recall=0.819, F1=0.801, AUC=0.938

| Routing | Avg MAE (W) | Peak MAE (W) | Peak hit |
|---|---:|---:|---:|
| E3 base only | 103.57 | 227.87 | 0.669 |
| Q1: E3 + clf + PeakWeighted hard (thr=0.8) | 108.24 | 234.29 | 0.723 |
| Q2: E3 + clf + Quantile80 hard (thr=0.8) | 110.93 | 241.62 | 0.741 |
| **Q3: E3 + clf + PeakOnly hard (thr=0.6)** | **106.15** | **221.75** | **0.713** |
| Q4: Soft blend (E3, Q80) | 113.52 | 233.51 | 0.775 |
| Q5: Soft blend (E3, PkW) | 112.42 | 226.89 | 0.757 |

---

### LSTM Experiments

| Model | Avg MAE (W) | Elapsed (s) |
|---|---:|---:|
| L1: LSTM baseline | 112.20 | 547 |
| L2: + House embedding | 107.52 | 563 |
| L3: + Multivariate | 108.34 | 512 |
| L4: BiLSTM + HouseEmb + Multivariate | 107.08 | 875 |

---

### Training Window Validation

**Source**: `TRAINING DAY SPLIT TEST/train_window_sweep/summary.json`

| Train days | MAE (W) | RMSE (W) | MAPE (%) |
|---|---:|---:|---:|
| 7 | 106.95 | 244.23 | 23.56 |
| 10 | 105.71 | 242.39 | 22.93 |
| 14 | 104.30 | 239.92 | 22.37 |
| 17 | 103.88 | 240.15 | 22.11 |
| 21 | **103.76** | 239.90 | 22.12 |

Split comparison (21/5/5 vs 25/1/5):

| Split | MAE (W) | RMSE (W) |
|---|---:|---:|
| 21 train / 5 val / 5 test | 103.76 | 239.90 |
| 25 train / 1 val / 5 test | **102.93** | 239.64 |

---

## NILM Disaggregation

### Refrigerator (35 Households, 1-Hz)

**Source**: `refrigerator/README.md` and experiment notebooks

| Experiment | Test MAE (W) | F1 |
|---|---:|---:|
| exp1: LightGBM v3 global | 28.69 | 0.764 |
| exp2: RandomForest (300 trees) | 34.57 (val) | — |
| exp2: HistGradientBoosting | 36.04 (val) | — |
| exp3: v4 features (107 feats) | 28.89 | — |
| exp4: Global + 2-day FT | 27.35 | 0.775 |
| exp5: Error analysis (FP=71%) | diagnostic | — |
| exp6: 2-stage clf+reg | 33.78+ | — |
| exp7: log1p target only | lower OFF err | — |
| **exp8: log1p + FT (final)** | **16.22** | **0.856** |

---

### Rice Cooker (subset of 55 households)

**Source**: `rice_cooker/rc_pp_config_v5.json`, `rice_cooker/rc_house_stats_v5.json`

| Model | MAE (W) | F1 |
|---|---:|---:|
| Final: 2-stage + adaptive FT | **15.1** | **0.650** |

Post-processing config (optimised on val): cls_thresh=0.68, smooth_window=7s,
min_on_sec=10s, min_off_sec=5s.

---

### TV (subset of 55 households)

**Source**: `MODELS/nilm models/nilm_tv.py` docstring, TV experiment notebooks

| Model | MAE (W) | F1 |
|---|---:|---:|
| Final: log1p LGB + FT | **31.8** | **0.632** |

---

## Notes on Result Provenance

- All forecasting MAEs are test-set averages over 55 houses, 5-day test window
- NILM MAEs are test-set averages over per-appliance test houses
- "Peak MAE" = MAE restricted to timesteps where ground truth > 80th-percentile threshold
- "Peak hit" = fraction of peak timesteps where predicted value also exceeds threshold
- Experiment round numbers (1–5, LSTM) correspond to `experiment.py` through
  `experiment5.py` / `experiment_lstm.py` in the raw workspace
