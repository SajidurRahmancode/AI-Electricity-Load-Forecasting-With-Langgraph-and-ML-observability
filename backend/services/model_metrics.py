# We calculate and normalize our model evaluation metrics and confidence scores here.

from __future__ import annotations

from typing import Any, Optional, Tuple


def extract_model_metrics(metrics: Any) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    # Extracts key regression metrics—like R², MAPE, and MAE—from our trained model dictionary.
    if not isinstance(metrics, dict):
        return None, None, None

    r2 = metrics.get("R2")
    mape_pct = metrics.get("MAPE_%")
    mae_mw = metrics.get("MAE")

    return (
        float(r2) if isinstance(r2, (int, float)) else None,
        float(mape_pct) if isinstance(mape_pct, (int, float)) else None,
        float(mae_mw) if isinstance(mae_mw, (int, float)) else None,
    )


def confidence_level_for_r2(r2: Optional[float]) -> str:
    # Translates a numerical R² score into an easy-to-understand confidence label for our API consumers.
    if isinstance(r2, (int, float)) and r2 >= 0.90:
        return "High"
    if isinstance(r2, (int, float)) and r2 >= 0.80:
        return "Medium"
    return "Low"

def get_confidence_degradation_curve(base_r2: Optional[float]) -> dict:
    """Calculates mathematical confidence decay across future time horizons."""
    base = float(base_r2) if isinstance(base_r2, (int, float)) else 0.90
    return {
        "24h": round(base, 3),
        "48h": round(base * 0.92, 3),  # 8% relative decay
        "72h": round(base * 0.85, 3),  # 15% relative decay
        "96h": round(base * 0.75, 3),  # 25% relative decay
        "120h": round(base * 0.60, 3)  # 40% relative decay
    }
