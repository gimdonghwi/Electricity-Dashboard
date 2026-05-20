# Model Artifacts

This folder holds trained model files. They are excluded from Git via `.gitignore`
because the binaries are too large for version control (tens to hundreds of MB each).

## How to Reproduce

Run the training notebooks in order, or run the finalised training scripts in `src/`:

| Training source | What it trains | Output files |
|---|---|---|
| `notebooks/02_nilm_refrigerator_experiments.ipynb` | Refrigerator global model + per-house FT | `nilm_fridge_global.txt`, `nilm_fridge_ft_models.pkl`, `nilm_fridge_meta.pkl` |
| `notebooks/03_nilm_rice_cooker_experiments.ipynb` | Rice cooker classifier + relative regressor | `nilm_rc_classifier.txt`, `nilm_rc_regressor.txt`, `nilm_rc_ft_models.pkl`, `nilm_rc_meta.pkl` |
| `notebooks/04_nilm_tv_experiments.ipynb` | TV global model + per-house FT | `nilm_tv_global.txt`, `nilm_tv_ft_models.pkl`, `nilm_tv_meta.pkl` |
| `notebooks/05_main_load_forecasting_experiments.ipynb` | E3 LightGBM 4-step models | `e3_lgb_models.pkl`, `house_ctx.pkl` |
| `notebooks/05_main_load_forecasting_experiments.ipynb` | Peak classifier + peak regressor (hybrid) | `e5_peak_classifier.pkl`, `e5_peak_models.pkl`, `e5_hybrid_meta.pkl` |

## Expected Directory Layout

```
models/
├─ nilm models/           ← subfolder; all files here are gitignored
│  ├─ nilm_fridge_global.txt       LightGBM booster (Huber loss, log1p target)
│  ├─ nilm_fridge_ft_models.pkl    dict: house_id → per-house fine-tuned booster
│  ├─ nilm_fridge_meta.pkl         feature names, ON threshold, house split
│  ├─ nilm_rc_classifier.txt       LightGBM binary classifier (ON/OFF)
│  ├─ nilm_rc_regressor.txt        LightGBM relative-target Huber regressor
│  ├─ nilm_rc_ft_models.pkl        dict: house_id → per-house FT (clf + reg)
│  ├─ nilm_rc_meta.pkl             feature names, PP config, house split
│  ├─ nilm_rc_house_stats.json     per-house ON statistics (Fix A/B fallback)
│  ├─ nilm_tv_global.txt           LightGBM booster (MSE loss, log1p target)
│  ├─ nilm_tv_ft_models.pkl        dict: house_id → per-house fine-tuned booster
│  └─ nilm_tv_meta.pkl             feature names, ON threshold, house split
│
├─ e3_lgb_models.pkl       list of 4 LightGBM boosters (steps 1–4, i.e. 15/30/45/60 min)
├─ house_ctx.pkl           dict: house_id → context feature dict (10 scalars)
├─ e5_hybrid_meta.pkl      peak routing config (chosen threshold, peak_pct, etc.)
├─ e5_peak_classifier.pkl  LightGBM binary classifier (peak / non-peak)
└─ e5_peak_models.pkl      list of 4 LightGBM peak-specialist boosters
```

> **Note on file sizes**: These are approximate and will vary depending on
> `num_boost_round` and early stopping. Expect each `_models.pkl` bundle
> to be 10–100 MB; the `_global.txt` / `_classifier.txt` files 5–20 MB each.
> Do not commit any of them; Git LFS is also not recommended at this scale —
> reproduce from the notebooks instead.

## Model Cards Summary

See `reports/model_cards.md` for full model card details including:
- architecture decisions and hyperparameters
- training data split (house-level for NILM, time-based for forecasting)
- validation strategy
- known failure modes
- per-house performance range
