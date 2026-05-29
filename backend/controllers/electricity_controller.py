# We register our electricity load forecasting routes here, connecting incoming API requests
# directly to our LangGraph orchestration engine and model status monitoring endpoints.

from __future__ import annotations

import logging
from typing import Optional, Dict, Any

from fastapi import APIRouter, Depends, Request, HTTPException, Body
from sqlalchemy.orm import Session

from backend.infrastructure.auth_guard import require_auth
from backend.services.electricity_model_service import ElectricityModelService
from backend.models import get_db
from backend.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post('/forecast/electricity-orchestrated')
@router.post('/forecast/electricity')
async def forecast_electricity_load(
    request: Request,
    data: dict = Body(default={}),
    current_user: User = Depends(require_auth),
    db: Session = Depends(get_db)
):
    # Triggers our LangGraph-orchestrated electricity load forecasting workflow for the requested location and days.
    location = data.get('location', 'Tokyo')
    # Validate and sanitize 'days' parameter, defaulting to 3 and capping at 3 to prevent excessive load
    try:
        days = max(1, min(int(data.get('days', 3)), 3))
    except (ValueError, TypeError):
        days = 3

    logger.info(
        'Electricity prediction request user_id=%s location=%s days=%s',
        current_user.id, location, days,
    )
    # Instantiate the model service directly
    try:
        em = ElectricityModelService()
    except Exception as exc:
        logger.error('Could not load electricity model service: %s', exc)
        em = None

    if em is None:
        raise HTTPException(
            status_code=503,
            detail={'success': False, 'error': 'Electricity model service is not available.'}
        )
        
    # LangGraph - Orchestrated prediction
    try:
        result = em.predict_for_weather_orchestrated(
            location=location,
            days=days,
            request_data=data,
        )
        
        # Save predictions to database
        if result and result.get('success'):
            from backend.models.forecast import LoadForecast, LoadForecastAudit
            from datetime import datetime
            
            hourly_series = result.get('hourly_series', [])
            model_info = result.get('model_info', {})
            method = result.get('method', 'electricity_model_pkl')
            model_path = model_info.get('model_type', 'unknown')
            model_version = model_info.get('version', '1.0')
            trace_id = result.get('orchestration_trace', {}).get('trace_id')
            
            for item in hourly_series:
                dt_str = item.get('datetime')
                load_mw = item.get('load_mw')
                features_hash = item.get('features_hash')
                
                if not dt_str or load_mw is None:
                    continue
                    
                forecast = LoadForecast(
                    location=location,
                    forecast_datetime=datetime.fromisoformat(dt_str),
                    horizon_hours=days * 24,
                    method=method,
                    predicted_load_mw=load_mw
                )
                db.add(forecast)
                db.flush() # flush to get the id
                
                audit = LoadForecastAudit(
                    forecast_id=forecast.id,
                    region=location,
                    model_path=model_path,
                    model_version=model_version,
                    features_hash=features_hash,
                    request_fingerprint=trace_id,
                    actor_id=current_user.id
                )
                db.add(audit)
                
            db.commit()
            
        return result
    # Error handling for the orchestrated prediction
    except Exception as e:
        logger.error('Electricity load prediction error: %s', e)
        db.rollback()
        raise HTTPException(status_code=500, detail={'success': False, 'error': str(e)})


@router.get('/electricity/model-status')
async def electricity_model_status(current_user: User = Depends(require_auth)):
    # Returns current health status, availability, and training metadata for our electricity forecasting model.
    try:
        primary = ElectricityModelService()
    except Exception as exc:
        logger.error('Could not load electricity model service: %s', exc)
        primary = None

    payload = {
        'success': True,
        'primary': primary.get_model_info() if primary is not None else {
            'available': False,
            'error': 'No electricity model available',
        },
    }
    return payload


@router.get('/observability/metrics')
def ml_observability_metrics(db: Session = Depends(get_db), current_user: User = Depends(require_auth)):
    # Returns live MLOps telemetry including rolling latency percentiles, success rates, and method breakdown.
    from backend.infrastructure.ml_observability import observability
    
    metrics = observability.get_dashboard_metrics()
    
    # Calculate Advanced Telemetry (Weekday vs Weekend, Duck Curve, Confidence Decay)
    try:
        from backend.models.forecast import LoadForecast
        from backend.services.electricity_model_service import ElectricityModelService
        from backend.services.model_metrics import get_confidence_degradation_curve

        # Fetch all forecasts (lightweight query for just datetime and load)
        forecasts = db.query(LoadForecast.forecast_datetime, LoadForecast.predicted_load_mw).all()
        
        # 1. Weekday vs Weekend
        weekday_loads = [f.predicted_load_mw for f in forecasts if f.forecast_datetime.weekday() < 5]
        weekend_loads = [f.predicted_load_mw for f in forecasts if f.forecast_datetime.weekday() >= 5]
        
        avg_weekday = sum(weekday_loads) / len(weekday_loads) if weekday_loads else 0
        avg_weekend = sum(weekend_loads) / len(weekend_loads) if weekend_loads else 0
        
        metrics['weekday_vs_weekend'] = {
            'weekday_avg_mw': round(avg_weekday, 2),
            'weekend_avg_mw': round(avg_weekend, 2)
        }

        # 2. 24-Hour Duck Curve
        hourly_loads = {i: [] for i in range(24)}
        for f in forecasts:
            hourly_loads[f.forecast_datetime.hour].append(f.predicted_load_mw)
            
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
