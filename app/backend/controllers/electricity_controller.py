# We register our electricity load forecasting routes here, connecting incoming API requests
# directly to our LangGraph orchestration engine and model status monitoring endpoints.

from __future__ import annotations

import logging
from typing import Optional, Dict, Any

from fastapi import APIRouter, Depends, Request, HTTPException, Body
from sqlalchemy.orm import Session

from app.backend.infrastructure.auth_guard import require_auth, enforce_rate_limit
from app.backend.services.electricity_model_service import ElectricityModelService
from app.backend.models import get_db
from app.backend.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter()

from app.backend.models.schemas import ForecastRequest

from app.backend.infrastructure.ml_observability import get_observability, MLObservabilityService

# Both paths must declare the rate limit: stacked route decorators register
# independent routes and do not share dependencies, and the frontend calls the
# -orchestrated alias.
@router.post('/forecast/electricity-orchestrated', dependencies=[Depends(enforce_rate_limit)])
@router.post('/forecast/electricity', dependencies=[Depends(enforce_rate_limit)])
# This endpoint triggers our electricity load forecasting workflow, 
# which is orchestrated by LangGraph to handle complex multi-step processes including data retrieval, feature engineering, model inference, and result aggregation.
def forecast_electricity_load(
    request: Request,
    payload: ForecastRequest = Body(default_factory=ForecastRequest),
    current_user: User = Depends(require_auth),
    db: Session = Depends(get_db),
    observability_service: MLObservabilityService = Depends(get_observability)
):
    # Triggers our LangGraph-orchestrated electricity load forecasting workflow for the requested location and days.
    location = payload.location
    days = payload.days
    data = payload.model_dump()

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
        
    import os
    from app.backend.infrastructure.jma_weather_features import resolve_jma_daily_forecasts
    jma_result = resolve_jma_daily_forecasts(
        location=location,
        days=days,
        max_staleness_hours=float(os.getenv('JMA_STALENESS_HOURS', '2.0')),
        db=db,
    )
    
    kwargs = {}
    if jma_result is not None:
        kwargs['weather_source'] = jma_result.get('_weather_source', 'jma_live')
        kwargs['daily_features'] = jma_result.get('day_features')

    # LangGraph - Orchestrated prediction
    try:
        result = em.predict_for_weather_orchestrated(
            location=location,
            days=days,
            observability_service=observability_service,
            request_data=data,
            **kwargs
        )
        
        # Save predictions to database
        if result and result.get('success'):
            from app.backend.models.forecast import LoadForecast, LoadForecastAudit
            from datetime import datetime
            
            hourly_series = result.get('hourly_series', [])
            model_info = result.get('model_info', {})
            method = result.get('method', 'electricity_model_pkl')
            model_path = model_info.get('model_type', 'unknown')
            model_version = model_info.get('version', '1.0')
            trace_id = result.get('orchestration_trace', {}).get('trace_id')
            
            # Collected here and recorded into the drift windows only after the
            # commit succeeds, so the ids we report are guaranteed to exist.
            recorded_rows = []

            for item in hourly_series:
                dt_str = item.get('datetime')
                load_mw = item.get('load_mw')
                features_hash = item.get('features_hash')

                if not dt_str or load_mw is None:
                    continue

                forecast_datetime = datetime.fromisoformat(dt_str)
                forecast = LoadForecast(
                    location=location,
                    forecast_datetime=forecast_datetime,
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

                recorded_rows.append({
                    'forecast_id': forecast.id,
                    'forecast_datetime': dt_str,
                    'horizon_hours': days * 24,
                    'predicted_load_mw': load_mw,
                    'features': item.get('drift_features') or {},
                })

            db.commit()

            # Observability must never break a successful forecast response.
            try:
                observability_service.record_forecast_rows(
                    region=location,
                    rows=recorded_rows,
                    method=method,
                    degraded_mode=bool(result.get('degraded_mode', False)),
                )
            except Exception as exc:
                logger.warning('Failed to record forecast predictions: %s', exc)

        return result
    # Error handling for the orchestrated prediction
    except Exception as e:
        logger.error('Electricity load prediction error: %s', e)
        db.rollback()
        raise HTTPException(status_code=500, detail={'success': False, 'error': str(e)})


@router.get('/electricity/model-status')
# This endpoint provides real-time health and availability status of our electricity forecasting model, 
# along with metadata about the current model version and training data.
def electricity_model_status(current_user: User = Depends(require_auth)):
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
# This endpoint returns live MLOps telemetry including rolling latency percentiles, success rates, and method breakdown.
def ml_observability_metrics(
    db: Session = Depends(get_db), 
    current_user: User = Depends(require_auth),
    observability_service: MLObservabilityService = Depends(get_observability)
):
    # Returns live MLOps telemetry including rolling latency percentiles, success rates, and method breakdown.
    metrics = observability_service.get_dashboard_metrics()
    
    # Calculate Advanced Telemetry (Weekday vs Weekend, Duck Curve, Confidence Decay)
    try:
        from app.backend.services.model_metrics import calculate_advanced_telemetry
        advanced_stats = calculate_advanced_telemetry(db)
        metrics.update(advanced_stats)
    except Exception as e:
        logger.error(f"Error calculating advanced stats: {e}")
        metrics['weekday_vs_weekend'] = {'weekday_avg_mw': 0, 'weekend_avg_mw': 0}
        metrics['duck_curve_24h'] = {}
        metrics['horizon_confidence'] = {}
        
    return metrics
