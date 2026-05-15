"""Helpers for normalizing model metrics and confidence levels."""

from __future__ import annotations

from typing import Any, Optional, Tuple


def extract_model_metrics(metrics: Any) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
    """Return (r^2, mape_pct, mae_mw, metrics_available) from arbitrary metric payload."""
    if not isinstance(metrics, dict):
        return None, None, None, False

    r2 = metrics.get("R2")
    mape_pct = metrics.get("MAPE_%")
    mae_mw = metrics.get("MAE")

    metrics_available = all(
        isinstance(metric, (int, float))
        for metric in (r2, mape_pct, mae_mw)
    )

    return (
        float(r2) if isinstance(r2, (int, float)) else None,
        float(mape_pct) if isinstance(mape_pct, (int, float)) else None,
        float(mae_mw) if isinstance(mae_mw, (int, float)) else None,
        metrics_available,
    )


def confidence_level_for_r2(r2: Optional[float]) -> str:
    """Map R2 score to API confidence label."""
    if isinstance(r2, (int, float)) and r2 >= 0.90:
        return "High"
    if isinstance(r2, (int, float)) and r2 >= 0.80:
        return "Medium"
    return "Low"
