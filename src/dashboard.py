"""
Digital Twin Dashboard — Plotly assembly helpers.

The dashboard combines:
  1. A 24-hour timeline of aggregate load (actual vs 1-hour-ahead forecast)
  2. NILM stacked-area breakdown (refrigerator, rice cooker, TV, residual)
  3. A peak-alert annotation when forecast exceeds the 80th-percentile threshold
  4. Per-appliance energy summary cards

Usage:
    from dashboard import build_digital_twin_figure
    fig = build_digital_twin_figure(house_id, ts_df, forecast_df, nilm_df)
    fig.show()   # or fig.write_html("dashboard.html")
"""
import numpy as np
import pandas as pd
from typing import Optional

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False
    print("plotly not installed — dashboard will not render.  pip install plotly")


def allocate_nilm_shares(
    forecast_w: np.ndarray,
    fridge_w: np.ndarray,
    rc_w: np.ndarray,
    tv_w: np.ndarray,
) -> dict:
    """Distribute forecast power among appliances using NILM share ratios.

    When NILM estimates sum to less than the forecast total, a 'residual'
    appliance absorbs the remainder (unmonitored devices).

    Parameters
    ----------
    forecast_w : (N,) forecast values in W (15-min steps)
    fridge_w   : (N,) refrigerator NILM at the same timestamps
    rc_w       : (N,) rice cooker NILM
    tv_w       : (N,) TV NILM

    Returns
    -------
    dict with keys: fridge, rice_cooker, tv, residual — each (N,) array
    """
    nilm_total = fridge_w + rc_w + tv_w
    scale = np.where(nilm_total > 1.0, forecast_w / nilm_total, 1.0)
    scale = np.clip(scale, 0, 5)   # cap blowup when nilm_total near 0

    fridge_alloc = np.minimum(fridge_w * scale, forecast_w)
    rc_alloc     = np.minimum(rc_w     * scale, forecast_w - fridge_alloc)
    tv_alloc     = np.minimum(tv_w     * scale, forecast_w - fridge_alloc - rc_alloc)
    residual     = np.maximum(forecast_w - fridge_alloc - rc_alloc - tv_alloc, 0)

    return {
        "fridge":      fridge_alloc,
        "rice_cooker": rc_alloc,
        "tv":          tv_alloc,
        "residual":    residual,
    }


def build_digital_twin_figure(
    house_id: str,
    timestamps: pd.DatetimeIndex,
    actual_w: np.ndarray,
    forecast_w: np.ndarray,
    fridge_w: np.ndarray,
    rc_w: np.ndarray,
    tv_w: np.ndarray,
    peak_threshold_w: Optional[float] = None,
    title_suffix: str = "",
) -> "go.Figure":
    """Assemble the 3-panel Plotly digital twin dashboard.

    Panel 1 (top):    Actual vs forecast total load + peak band
    Panel 2 (middle): NILM stacked-area breakdown
    Panel 3 (bottom): Instantaneous appliance power bars (latest timestep)
    """
    if not _PLOTLY_AVAILABLE:
        raise RuntimeError("plotly is required for the dashboard.  pip install plotly")

    alloc = allocate_nilm_shares(forecast_w, fridge_w, rc_w, tv_w)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.45, 0.35, 0.20],
        subplot_titles=[
            f"{house_id} — Total load: actual vs forecast",
            "NILM appliance breakdown (allocated from forecast)",
            "Current snapshot (latest timestep)",
        ],
        vertical_spacing=0.08,
    )

    # ── Panel 1: Actual vs forecast ───────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=timestamps, y=actual_w,
        name="Actual", line=dict(color="#4C72B0", width=2),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=timestamps, y=forecast_w,
        name="Forecast (1h ahead)", line=dict(color="#DD8452", width=2, dash="dash"),
    ), row=1, col=1)

    if peak_threshold_w is not None:
        fig.add_hline(
            y=peak_threshold_w, line_dash="dot", line_color="red",
            annotation_text=f"Peak threshold {peak_threshold_w:.0f} W",
            annotation_position="top right", row=1, col=1,
        )

    # ── Panel 2: NILM stacked area ────────────────────────────────────────────
    colors = {
        "fridge":      "#4DBEEE",
        "rice_cooker": "#EDB120",
        "tv":          "#77AC30",
        "residual":    "#D0D0D0",
    }
    labels = {
        "fridge": "Refrigerator", "rice_cooker": "Rice cooker",
        "tv": "TV", "residual": "Residual (other)",
    }
    stack_base = np.zeros(len(timestamps))
    for key in ["fridge", "rice_cooker", "tv", "residual"]:
        vals = alloc[key]
        fig.add_trace(go.Scatter(
            x=timestamps, y=stack_base + vals,
            name=labels[key],
            fill="tonexty" if key != "fridge" else "tozeroy",
            mode="none",
            stackgroup="nilm",
            fillcolor=colors[key],
            line=dict(width=0),
        ), row=2, col=1)
        stack_base = stack_base + vals

    # ── Panel 3: Latest snapshot bar ──────────────────────────────────────────
    latest_vals = [alloc["fridge"][-1], alloc["rice_cooker"][-1],
                   alloc["tv"][-1], alloc["residual"][-1]]
    latest_lbls = ["Refrigerator", "Rice cooker", "TV", "Residual"]
    latest_clrs = [colors["fridge"], colors["rice_cooker"],
                   colors["tv"],     colors["residual"]]
    fig.add_trace(go.Bar(
        x=latest_lbls, y=latest_vals,
        marker_color=latest_clrs, showlegend=False,
        text=[f"{v:.0f} W" for v in latest_vals],
        textposition="outside",
    ), row=3, col=1)

    # ── Layout ────────────────────────────────────────────────────────────────
    fig.update_layout(
        title=f"Household Electricity Digital Twin — {house_id}{title_suffix}",
        height=750,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Power (W)", row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", row=2, col=1)
    fig.update_yaxes(title_text="Power (W)", row=3, col=1)

    return fig
