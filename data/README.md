# Data

Raw data files are **not included** in this repository. The dataset consists of
private smart-meter recordings from 55 Korean households and cannot be redistributed.

## Expected HDF5 Schema

All files use the HDF5 format (`.h5`). Install `h5py` to access them.

### `forecasting_house_data.h5` — 15-min aggregate (forecasting task)

```
/<house_id>/
    main_15min    : float32 (T, 7)   — 15-min downsampled, 7 channels
    attrs:
        mean_power        : float  — mean active power (training period only)
        max_power         : float  — max active power (training period only)
        temperature       : float  — regional average temperature (°C)
        humidity          : float  — regional average humidity (%)
        n_appliances      : int    — number of sub-metered appliances
        house_type        : str    — household size category (Korean label)
        residential_type  : str    — dwelling type (아파트 / 빌라 / 단독주택 …)
        residential_area  : str    — floor area category
        n_days            : int    — number of days of data (~31)
```

The 7 channels in order:

| Index | Name | Unit |
|---|---|---|
| 0 | active_power | W |
| 1 | voltage | V |
| 2 | current | A |
| 3 | apparent_power | VA |
| 4 | reactive_power | VAR |
| 5 | power_factor | – |
| 6 | phase_difference | ° |

### `house_data.h5` — 1-Hz refrigerator sub-metered data

```
/<house_id>/
    main   : float32 (T, 7)  — 1-Hz main panel (same 7 channels)
    fridge : float32 (T,)    — 1-Hz refrigerator power in W
    attrs: n_days
```

### `rice_cooker_house_data.h5`

```
/<house_id>/
    main        : float32 (T, 7)
    rice_cooker : float32 (T,)
    attrs: n_days
```

### `tv_house_data.h5`

```
/<house_id>/
    main : float32 (T, 7)
    tv   : float32 (T,)
    attrs: n_days
```

## Data Statistics

| Property | Value |
|---|---|
| Number of households | 55 (forecasting), 35 (NILM) |
| Recording length | ~31 days each |
| Sampling rate | 1 Hz (raw) → 15-min for forecasting |
| Aggregate mean power | 50 – 450 W per household |
| Refrigerator mean power (ON) | 80 – 200 W |
| Rice cooker mean power (ON) | 100 – 700 W |
| TV mean power (ON) | 30 – 150 W |

## Preprocessing Steps

See `notebooks/01_preprocessing_pipeline.ipynb` for the full pipeline:

1. Remove missing / zero-padding windows
2. Outlier clipping (per-house 99.9th percentile)
3. Downsample 1-Hz → 15-min (mean aggregation)
4. Compute per-house metadata attributes
5. Verify min/max physically plausible ranges
6. Save to HDF5 with consistent dtype (float32)
