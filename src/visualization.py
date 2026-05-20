"""Shared plotting utilities for experiment notebooks."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from typing import Dict, List, Optional


def plot_mae_comparison(
    experiment_names: List[str],
    avg_maes: List[float],
    baseline: float,
    title: str = "Experiment MAE Comparison",
    figsize=(10, 5),
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(experiment_names)))
    bars = ax.bar(range(len(experiment_names)), avg_maes, color=colors,
                  alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.axhline(baseline, color="red", linestyle="--", linewidth=1.5,
               label=f"Baseline {baseline:.1f} W")
    for bar, v in zip(bars, avg_maes):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5,
                f"{v:.1f} W", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(experiment_names)))
    ax.set_xticklabels(experiment_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Avg MAE (W)")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, max(avg_maes) * 1.18)
    plt.tight_layout()
    return fig


def plot_per_house_mae(
    house_maes_dict: Dict[str, Dict[str, float]],
    title: str = "Per-house MAE",
    figsize=(16, 5),
) -> plt.Figure:
    all_houses = sorted({h for d in house_maes_dict.values() for h in d})
    x = np.arange(len(all_houses))
    n = len(house_maes_dict)
    w = 0.8 / max(n, 1)
    colors = plt.cm.tab10(np.linspace(0, 0.9, n))

    fig, ax = plt.subplots(figsize=figsize)
    for i, (label, house_maes) in enumerate(house_maes_dict.items()):
        vals = [house_maes.get(h, 0) for h in all_houses]
        ax.bar(x + (i - n / 2 + 0.5) * w, vals, w, color=colors[i],
               alpha=0.75, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(all_houses, rotation=90, fontsize=6)
    ax.set_ylabel("MAE (W)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def plot_prediction_sample(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    house_id: str,
    model_name: str,
    n_hours: int = 120,
    steps_per_hour: int = 4,
    figsize=(14, 4),
) -> plt.Figure:
    n = min(n_hours * steps_per_hour, len(y_true))
    t = np.arange(n) / steps_per_hour
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, y_true[:n], label="Actual", color="steelblue", linewidth=1)
    ax.plot(t, np.clip(y_pred[:n], 0, None), label=f"Predicted ({model_name})",
            color="orange", linewidth=1, linestyle="--")
    mae = np.mean(np.abs(y_true[:n] - np.clip(y_pred[:n], 0, None)))
    ax.set_xlabel("Hours")
    ax.set_ylabel("Active Power (W)")
    ax.set_title(f"{house_id} — {model_name}  (MAE={mae:.1f} W, first {n_hours}h shown)")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_nilm_result(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    house_id: str,
    appliance: str,
    n_hours: int = 24,
    figsize=(14, 4),
) -> plt.Figure:
    n = min(n_hours * 3600, len(y_true))
    t = np.arange(n) / 3600
    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(t, 0, y_true[:n], alpha=0.3, color="steelblue", label="Ground truth")
    ax.plot(t, np.clip(y_pred[:n], 0, None), color="orange",
            linewidth=1, label="Predicted")
    mae = np.mean(np.abs(y_true[:n] - np.clip(y_pred[:n], 0, None)))
    ax.set_xlabel("Hours")
    ax.set_ylabel("Power (W)")
    ax.set_title(f"{house_id} — {appliance} NILM  (MAE={mae:.1f} W)")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_train_window_sweep(
    train_days: List[int],
    maes: List[float],
    figsize=(7, 4),
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(train_days, maes, "o-", color="steelblue", linewidth=2, markersize=6)
    for x, y in zip(train_days, maes):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Training window (days)")
    ax.set_ylabel("Test MAE (W)")
    ax.set_title("Forecasting accuracy vs training window length")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    return fig
