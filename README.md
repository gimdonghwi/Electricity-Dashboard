# Household Electricity Digital Twin

A research-to-demo project that builds a **household electricity digital twin** from raw smart-meter data.
The system combines **Non-Intrusive Load Monitoring (NILM)** disaggregation for three appliances
with a **1-hour-ahead load forecasting** model (four 15-minute steps, reported as average MAE),
and wraps both into an interactive dashboard that visualises estimated per-appliance consumption.

---

## Why NILM + Forecasting = Digital Twin

A digital twin of a household's electricity system needs two things:

| Capability | What it answers |
|---|---|
| **Forecasting** | What will total load be 15 / 30 / 45 / 60 min from now? |
| **NILM disaggregation** | Which appliance is responsible for the load right now? |

Combining both allows the twin to say: *"At 18:30 your load will be ~450 W — roughly 130 W from the refrigerator cycling, 200 W from the rice cooker, and 120 W from the TV."*

---

## Dataset

The dataset contains **1-Hz smart-meter readings from 55 Korean households** (~31 days each).
Each household provides 7 electrical channels:

| Channel | Unit | Notes |
|---|---|---|
| `active_power` | W | Primary forecasting / NILM target |
| `voltage` | V | Near-constant; excluded from most feature sets |
| `current` | A | Correlated with active power |
| `apparent_power` | VA | Used as cross-check |
| `reactive_power` | VAR | Informative for appliance type |
| `power_factor` | – | Ratio of active to apparent power |
| `phase_difference` | ° | Useful for inductive loads (compressor) |

For forecasting the 1-Hz data is downsampled to **15-minute intervals** (4 steps per hour).
NILM models operate on the **raw 1-Hz signal** using rolling windows and lag features.

> **Data not included.** The raw HDF5 files are private. See `data/README.md` for the expected
> schema and how to plug in your own dataset.

---

## Project Architecture

```
Raw 1-Hz HDF5
    │
    ├─ Preprocessing pipeline
    │      │
    │      ├─ NILM features (87 cols, 1-Hz)
    │      │      ├─ Refrigerator  → log1p LightGBM + per-house FT  → ~16 W MAE
    │      │      ├─ Rice cooker   → 2-stage classifier+regressor    → ~15 W MAE
    │      │      └─ TV            → log1p LightGBM + per-house FT  → ~32 W MAE
    │      │
    │      └─ Forecasting features (80 cols, 15-min)
    │             └─ 4-step LightGBM global model (E3)              → ~104 W avg MAE (15–60 min)
    │
    └─ Digital Twin Dashboard (Plotly + ipywidgets)
           ├─ 15/30/45/60-min step-ahead forecast
           ├─ NILM share allocation (residual = ~69 % — only 3 appliances labelled)
           └─ Peak routing metadata in hover tooltip (alert UI: future work)
```

---

## Repository Structure

```
electricity-digital-twin/
├─ README.md
├─ requirements.txt
├─ .gitignore
│
├─ notebooks/
│  ├─ 00_project_overview.ipynb          ← start here
│  ├─ 01_preprocessing_pipeline.ipynb
│  ├─ 02_nilm_refrigerator_experiments.ipynb
│  ├─ 03_nilm_rice_cooker_experiments.ipynb
│  ├─ 04_nilm_tv_experiments.ipynb
│  ├─ 05_main_load_forecasting_experiments.ipynb
│  ├─ 06_training_window_validation.ipynb
│  └─ 07_digital_twin_dashboard_demo.ipynb  ← static demo, E3 model, HTML output
│
├─ Dashboards(Simulation)/
│  ├─ dashboard_interactive.ipynb   ← full interactive dashboard (E5 + Q3, ipywidgets)
│  └─ style.css                     ← UI theme injected at runtime
│
├─ src/
│  ├─ config.py             ← path / hyperparameter constants
│  ├─ preprocessing.py      ← HDF5 loading, downsampling, split helpers
│  ├─ nilm_features.py      ← 87-feature extractor shared by all NILM models
│  ├─ nilm_models.py        ← train / predict / postprocess for all 3 appliances
│  ├─ forecasting_features.py ← 15-min feature builder (lags, rolls, EWM, ctx)
│  ├─ forecasting_models.py   ← 4-step LightGBM, peak classifier, hybrid routing
│  ├─ dashboard.py          ← Plotly dashboard assembly
│  └─ visualization.py      ← shared plotting helpers
│
├─ configs/
│  └─ paths.example.yaml    ← copy to paths.yaml and fill in local data paths
│
├─ models/
│  └─ README.md             ← expected model artifacts and how to reproduce them
│
├─ data/
│  └─ README.md             ← expected HDF5 schema and data preparation notes
│
├─ reports/
│  ├─ experiment_timeline.md
│  ├─ model_cards.md
│  └─ results_summary.md
│
└─ assets/
   └─ README.md
```

---

## Quick Start

Key packages: `numpy pandas polars lightgbm h5py plotly ipywidgets joblib pyyaml`
(full list in `requirements.txt`; `polars` is required for the interactive dashboard)

```bash
# 1. Clone and install dependencies
git clone <repo-url>
cd electricity-digital-twin
pip install -r requirements.txt

# 2. Configure local paths
cp configs/paths.example.yaml configs/paths.yaml
# Edit paths.yaml → set DATA_DIR to your HDF5 root

# 3. Run notebooks in order
jupyter notebook notebooks/00_project_overview.ipynb
```

If you have the trained model artifacts (`.txt` / `.pkl` files from `models/`), you can skip
straight to notebook 07 for the dashboard demo.

---

## Experiment Results Summary

### NILM Disaggregation

| Appliance | Baseline MAE | Final MAE | F1 | Key technique |
|---|---:|---:|---:|---|
| Refrigerator | 28.7 W | **16.2 W** | 0.856 | log1p target + per-house FT |
| Rice cooker  | ~40 W  | **15.1 W** | 0.650 | 2-stage clf+reg + adaptive FT |
| TV           | ~35 W  | **31.8 W** | 0.632 | log1p target + per-house FT |

### 15-min Load Forecasting (55 households, avg MAE)

| Experiment | Avg MAE | Note |
|---|---:|---|
| A: Global LightGBM, univariate (exp1 baseline) | 128.2 W | starting point |
| E3: Global LightGBM, 4-step (15/30/45/60 min), multivariate | **103.6 W** | best overall, avg across 4 steps |
| LSTM with house embedding | 107.5 W | 9× slower, −4 W vs E3 |
| Hybrid peak-routing (Q3) | 106.2 W | better peak hit rate |

---

## What is Intentionally Excluded

| Item | Reason |
|---|---|
| `*.h5` data files | Private household data — not distributable |
| `*.pkl` / `*.txt` model binaries | Too large for Git; see `models/README.md` to reproduce |
| Raw experiment scripts (`experiment.py`, `experiment2.py` …) | Replaced by clean notebooks |
| LSTM `.pt` checkpoints | Large; reproducible via notebook 05 |

---

## Limitations and Future Work

- **Data ceiling**: performance saturates at ~31 days of training data per house; longer histories would likely improve further.
- **NILM blind spot**: rice cooker and TV have low duty cycles and unpredictable usage patterns — structured temporal models (e.g., HMM or seq2seq) may help.
- **Peak forecasting**: the hybrid E3+classifier routing improves peak detection (F1 0.80) but at a small cost to average MAE. A dedicated extreme-value model remains open.
- **Deployment**: the dashboard currently runs on static test data. Real-time integration with a smart-meter API would complete the twin.
- **More appliances**: air conditioners, washing machines, and EV chargers are the next high-impact candidates for NILM.

---

## Acknowledgements

Dataset: Korean household smart-meter dataset (private, 55 homes, ~31 days, 1-Hz, 7-channel).
