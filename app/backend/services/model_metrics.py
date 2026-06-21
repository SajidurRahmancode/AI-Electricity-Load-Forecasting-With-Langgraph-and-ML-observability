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


def calculate_advanced_telemetry(db) -> dict:
    # Calculates advanced observability metrics (Weekday vs Weekend, Duck Curve, Confidence Decay) 
    # to keep the controller clean.
    import logging
    from app.backend.models.forecast import LoadForecast
    from app.backend.services.electricity_model_service import ElectricityModelService
    
    logger = logging.getLogger(__name__)
    metrics = {}
    
    try:
        # Fetch all forecasts, ordered by ID ascending so the newest predictions overwrite older ones
        forecast_records = db.query(
            LoadForecast.forecast_datetime, 
            LoadForecast.predicted_load_mw
        ).order_by(LoadForecast.id.asc()).all()
        
        # Deduplicate: Keep only the latest prediction for each forecast hour
        latest_predictions = {}
        for f in forecast_records:
            latest_predictions[f.forecast_datetime] = f.predicted_load_mw
            
        # 1. Weekday vs Weekend
        weekday_loads = [load for dt, load in latest_predictions.items() if dt.weekday() < 5]
        weekend_loads = [load for dt, load in latest_predictions.items() if dt.weekday() >= 5]
        
        avg_weekday = sum(weekday_loads) / len(weekday_loads) if weekday_loads else 0
        avg_weekend = sum(weekend_loads) / len(weekend_loads) if weekend_loads else 0
        
        metrics['weekday_vs_weekend'] = {
            'weekday_avg_mw': round(avg_weekday, 2),
            'weekend_avg_mw': round(avg_weekend, 2)
        }

        # 2. 24-Hour Duck Curve
        hourly_loads = {i: [] for i in range(24)}
        for dt, load in latest_predictions.items():
            hourly_loads[dt.hour].append(load)
            
        duck_curve = {
            f"{str(hour).zfill(2)}:00": round(sum(loads) / len(loads), 2) if loads else 0 
            for hour, loads in hourly_loads.items()
        }
        metrics['duck_curve_24h'] = duck_curve
        
        # 3. Confidence Degradation Curve
        try:
            em = ElectricityModelService()
            model_info = em.get_model_info()
            base_r2 = model_info.get('test_metrics', {}).get('R2', 0.90)
        except Exception:
            base_r2 = 0.90
            
        metrics['horizon_confidence'] = get_confidence_degradation_curve(base_r2)

    except Exception as e:
        logger.error(f"Error calculating advanced stats: {e}")
        metrics['weekday_vs_weekend'] = {'weekday_avg_mw': 0, 'weekend_avg_mw': 0}
        metrics['duck_curve_24h'] = {}
        metrics['horizon_confidence'] = {}
        
    return metrics
