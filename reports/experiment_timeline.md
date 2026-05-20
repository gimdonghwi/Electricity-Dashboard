# Experiment Timeline

This document traces the full research sequence from initial baseline to the
final digital twin system. Each stage explains what was tried, what worked,
what failed, and why the next step was taken.

---

## Phase 0 — Data Preparation

**Goal**: Convert raw smart-meter recordings into analysis-ready HDF5 files.

The dataset consists of 1-Hz readings from 55 Korean households (~31 days each).
Seven electrical channels are recorded simultaneously: active_power, voltage,
current, apparent_power, reactive_power, power_factor, phase_difference.

Key preprocessing decisions:
- Per-house outlier clipping at 99.9th percentile to remove measurement artifacts
- 1-Hz → 15-min downsampling for the forecasting task (mean aggregation preserves energy)
- Metadata attributes (household size, dwelling type, floor area) encoded as HDF5 attrs
- House context features recomputed from training period only to prevent data leakage
  (mean/max power derived from test period would artificially boost peak-detection metrics)

**Output**: 4 HDF5 files — forecasting_house_data.h5, house_data.h5,
rice_cooker_house_data.h5, tv_house_data.h5.

---

## Phase 1 — Main Panel Load Forecasting

### Experiment 1 (exp1): Global vs Per-house, Univariate vs Multivariate

**Question**: Does training separate per-house models help? Do extra electrical
channels (reactive power, power factor) improve univariate active-power forecasts?

**Setup**: 4 configurations (2×2 grid), LightGBM L1 objective, 1-step-ahead
(15 min), 21 days train / 5 days val / remainder test.

| Config | Avg MAE |
|---|---:|
| A: Global + univariate | 128.2 W |
| B: Per-house + univariate | 130.6 W |
| C: Global + multivariate | 127.7 W |
| D: Per-house + multivariate | 129.7 W |

**Finding**: Global model marginally beats per-house. With only 31 days of data
per house, per-house models don't have enough samples to outperform a global model
that pools all 55 households. Multivariate channels offer tiny improvement
(< 1 W) at 40% more training time.

**Decision**: Keep Global model. Revisit multivariate channels in Exp 3 with richer features.

---

### Experiment 2 (exp2): Rich Feature Engineering

**Question**: Can better lag/roll/EWM features close the gap to baseline (103.67 W)?

**Setup**: Same global LightGBM, but expanded feature set:
- More lag steps (up to 288 steps = 72 h)
- Rolling windows at 5 scales (1h, 3h, 6h, 12h, 24h)
- Exponential weighted means at 3 spans

| Config | Avg MAE | Features |
|---|---:|---:|
| A2: Baseline replication | 118.8 W | 66 |
| E: + Multivariate cols | 118.4 W | 80 |
| F: + Rich time features | 119.1 W | 71 |
| G: Multi + Rich time | 118.9 W | 85 |

**Finding**: 10 W drop from Exp 1 just from richer temporal features. The target
baseline of 103.67 W requires a structural change — not just more features.

**Decision**: The baseline must use a multi-step output structure (4 models × 4 steps).
This was identified by reverse-engineering the original benchmark code.

---

### Experiment 3 (exp3): Multi-step Output + Full Replication

**Breakthrough**: The 103.67 W benchmark used 4 separate models (one per 15-min
step ahead) with averaged test MAE. A single-step model cannot replicate this.

**Setup**: Train 4 LightGBM models (step 1/2/3/4), global model, 80 features,
num_leaves=255, lr=0.03, early_stopping=200.

| Config | MAE |
|---|---:|
| A3: Full baseline replication | 103.9 W |
| E3: + reactive_power / power_factor | 103.6 W |
| I: Deep LGB (leaves=511, tuned) | ~104 W |

**Finding**: Multi-step structure is the key — going from 119 W → 103.9 W in one step.
Multivariate features (reactive + power_factor) add a small consistent improvement.
Deeper trees (leaves=511) don't help.

**Decision**: E3 is the production baseline. Next: can we improve peak prediction?

---

### Experiment 4 (exp4): Peak-aware Modifications

**Motivation**: Error analysis on Exp 3 shows that peak timesteps (top 20% load)
have disproportionately large errors. The E3 model systematically under-predicts peaks.

Approaches tried:
- **Peak features (N)**: Add 7 features describing proximity to peak threshold →
  MAE=103.53 W (new best), but peak_hit unchanged at 0.556.
- **Asymmetric L1 loss (K)**: Penalise under-prediction 2× → catastrophic MAE=427 W.
  LightGBM's native asymmetric loss is poorly calibrated for this range.
- **Sample weights y^1.5 (L)**: Up-weight high-load samples →
  MAE=134 W, peak_hit=0.68. Better peak detection, worse average MAE.
- **Quantile 0.80 objective (M)**: Targets 80th percentile as "expected value" →
  MAE=130 W, peak_hit=0.71. Consistent peak improvement but 26 W MAE cost.

**Finding**: No single modification improves both average MAE and peak accuracy.
A routing strategy is needed.

---

### Experiment 5 (exp5): 3-stage Hybrid Peak Routing

**Design**: Train a binary peak classifier, then route test samples to either
the base regressor (E3) or a peak-specialist model depending on classifier confidence.

```
Peak classifier  →  p_peak
   p_peak >= threshold  →  use peak regressor
   p_peak <  threshold  →  use E3 base regressor
```

Peak classifier performance: precision=0.783, recall=0.819, F1=0.801, AUC=0.938.

| Config | Avg MAE | Peak MAE | Peak hit |
|---|---:|---:|---:|
| E3 (baseline) | 103.57 W | 316 W | 0.556 |
| Q1: clf + PeakWeighted hard | 108.2 W | 234 W | 0.723 |
| Q2: clf + Quantile80 hard | 110.9 W | 242 W | 0.741 |
| Q3: clf + PeakOnly hard | 106.2 W | 222 W | **0.713** |
| Q4: soft blend (E3, Q80) | 113.5 W | 234 W | 0.775 |
| Q5: soft blend (E3, PkW) | 112.4 W | 227 W | 0.757 |

**Finding**: Q3 (hard routing to a peak-only model at threshold=0.6) gives the best
overall peak MAE (222 W) while limiting average MAE cost to +2.6 W vs E3.
Soft blending further improves peak_hit but at higher average MAE.

**Decision**: Use E3 for average MAE applications, Q3 for peak-aware alerts.

---

### LSTM Experiments

**Motivation**: LightGBM is a strong tree-based model. Would a sequence model capture
temporal patterns better given 72-h lookback?

| Model | MAE | Elapsed |
|---|---:|---:|
| L1: LSTM baseline | 112.2 W | ~9 min |
| L2: + House embedding | 107.5 W | ~9 min |
| L3: + Multivariate | 108.3 W | ~9 min |
| L4: BiLSTM + all | 107.1 W | ~15 min |

**Finding**: Best LSTM (L4 BiLSTM) reaches 107.1 W — 3.5 W worse than E3 LightGBM,
at 9–15× longer training time. For this dataset size and 15-min granularity,
tabular features with LightGBM outperform LSTM.

---

### Training Window Validation

**Question**: How much training data is enough? Is 21 days the ceiling?

| Train days | MAE |
|---|---:|
| 7 | 106.95 W |
| 10 | 105.71 W |
| 14 | 104.30 W |
| 17 | 103.88 W |
| 21 | 103.76 W |

**Finding**: Large gains from 7→14 days; diminishing returns after 17 days.
The model saturates with 21-day windows — the bottleneck is feature richness and
model architecture, not data quantity. A split comparison (21/5/5 vs 25/1/5)
showed 25 train days gains only 0.83 W at the cost of noisier model selection.

---

## Phase 2 — NILM Appliance Disaggregation

### Refrigerator NILM

8-stage experiment progression:

| Experiment | Test MAE | F1 | Key change |
|---|---:|---:|---|
| exp1: LightGBM global baseline | 28.7 W | 0.764 | 87 features, Huber loss |
| exp2: sklearn alternatives | 34–36 W | — | RF & HistGB both worse |
| exp3: v4 feature set (+time, +cycle) | 28.9 W | — | More features but no gain |
| exp4: per-house fine-tuning | 27.4 W | 0.775 | 2-day adaptation |
| exp5: error analysis | — | — | FP = 71% of MAE → key bottleneck |
| exp6: 2-stage classifier+regressor | 33.8 W | — | Classifier also predicts all-ON |
| exp7: log1p target transform | — | — | OFF MAE -39%, ON gains mixed |
| exp8: log1p + fine-tuning (final) | **16.2 W** | **0.856** | Combined effect |

**Key insight (exp5)**: 71% of MAE comes from False Positives — the model
predicts fridge ON during periods when it is actually OFF. This happens because
the fridge signal (80–200 W) is easily confused with other appliances in the
aggregate. The log1p transform corrects this by heavily penalising OFF mispredictions
in log space, where values near zero get amplified.

---

### Rice Cooker NILM

The rice cooker is harder than the refrigerator:
- Irregular usage pattern (once or twice per day, often at specific meal times)
- Wide power range across households (100–700 W) — no single regression target
- Some households have near-zero ON samples in the training window

**Solution**: 2-stage pipeline
1. Binary classifier (LightGBM, binary_logloss) detects ON/OFF
2. Relative regressor (predict y / house_mean_on) adapts to per-house wattage
3. Adaptive fine-tuning with two failure-mode fixes:
   - Fix A: all-OFF household → use global ON statistics instead of house stats
   - Fix B: very few ON samples → fall back to global threshold

**Best result**: MAE ~15.1 W, F1 0.650, classification threshold 0.68

---

### TV NILM

TV is the most difficult appliance:
- Low standby power (< 5 W) — threshold set to 5 W
- Highly variable usage times (no strong meal-time pattern)
- Power range 30–150 W overlaps with many other devices

Approach: Same log1p LightGBM + per-house FT pipeline as refrigerator, but with
MSE objective (Huber was less stable for TV's lower power range).

**Best result**: MAE ~31.8 W, F1 0.632

---

## Phase 3 — Digital Twin Integration

The final system combines forecasting and NILM into a unified dashboard:

1. **Forecast**: E3 model predicts total household load 1 hour ahead (15-min steps)
2. **NILM**: Per-house FT models estimate current instantaneous appliance consumption
3. **Allocation**: NILM estimates are scaled to match the forecast total, distributing
   the load across appliances proportionally
4. **Peak alert**: If forecast > 80th-percentile threshold, a red alert annotation appears
5. **Dashboard**: Three-panel Plotly figure (total load, stacked area, latest snapshot)

---

## Summary of All Best Results

| Task | Model | Metric | Value |
|---|---|---|---|
| Load forecasting | E3 LightGBM (4-step) | Avg MAE (55 houses) | **103.5 W** |
| Load forecasting | E3 + Q3 hybrid | Peak hit rate | **71.3%** |
| Refrigerator NILM | log1p LGB + FT | Test MAE | **16.2 W** |
| Refrigerator NILM | log1p LGB + FT | F1 | **0.856** |
| Rice cooker NILM | 2-stage clf+reg + adaptive FT | Test MAE | **15.1 W** |
| TV NILM | log1p LGB + FT | Test MAE | **31.8 W** |
| LSTM (comparison) | BiLSTM + house emb | Avg MAE | 107.1 W |
