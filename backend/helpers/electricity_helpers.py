"""Electricity model helpers extracted from routes.py."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from backend.infrastructure.auth_guard import get_request_actor
from backend.models import db, LoadForecast, LoadForecastAudit
from backend.helpers.utils import as_float, as_int, hash_payload

logger = logging.getLogger(__name__)


def extract_predicted_load_mw(result: Dict[str, Any]) -> Optional[float]:
    """Extract predicted load (MW) from *result*, trying multiple key names."""
    if not isinstance(result, dict):
        return None
    for key in ('predicted_load_mw', 'predicted_avg_mw', 'forecast_load_mw'):
        value = as_float(result.get(key))
        if value is not None:
            return value
    return None


def infer_horizon_hours(request_data: Dict[str, Any], result: Dict[str, Any]) -> int:
    """Derive forecast horizon in hours from request or result; default 24, clamped to [1, 336]."""
    hours = as_float((request_data or {}).get('horizon_hours'))
    if hours is None:
        for key in ('days', 'prediction_days', 'timeframe'):
            days = as_float((request_data or {}).get(key))
            if days is not None:
                hours = days * 24.0
                break
    if hours is None:
        for key in ('days', 'prediction_days', 'timeframe'):
            days = as_float((result or {}).get(key))
            if days is not None:
                hours = days * 24.0
                break
    if hours is None:
        hours = 24.0
    return int(max(1, min(24 * 14, round(hours))))


def persist_forecast_ledger_entry(
    result: Dict[str, Any],
    request_data: Dict[str, Any],
    default_location: str,
    default_method: str,
) -> Optional[Dict[str, Any]]:
    """Persist forecast output for auditability and deterministic feedback linking."""
    logger.debug("Persisting forecast ledger: location=%s method=%s", default_location, default_method)
    if not isinstance(result, dict) or not result.get('success'):
        return None

    predicted = extract_predicted_load_mw(result)
    if predicted is None:
        return None

    location = str(
        result.get('model_region')
        or (request_data or {}).get('region')
        or (request_data or {}).get('location')
        or default_location
        or 'default'
    ).strip() or 'default'

    method = str(result.get('method') or default_method)
    horizon_hours = infer_horizon_hours(request_data or {}, result)
    actor = get_request_actor()
    actor_id = as_int(actor.get('actor_id'))
    actor_type = str(actor.get('actor_type') or 'session_user')

    model_info = (result.get('model_info') or {}) if isinstance(result.get('model_info'), dict) else {}
    model_path = str(result.get('model_path') or model_info.get('model_path') or '') or None
    model_version = str(
        result.get('model_version')
        or model_info.get('version')
        or model_info.get('model_type')
        or ''
    ) or None

    features_payload = {
        'forecast_temp': (request_data or {}).get('forecast_temp'),
        'forecast_humidity': (request_data or {}).get('forecast_humidity'),
        'forecast_solar': (request_data or {}).get('forecast_solar'),
        'forecast_wind': (request_data or {}).get('forecast_wind'),
        'forecast_rain': (request_data or {}).get('forecast_rain'),
        'forecast_cloud': (request_data or {}).get('forecast_cloud'),
        'belnder_forecast': (request_data or {}).get('belnder_forecast'),
        'is_holiday': (request_data or {}).get('is_holiday'),
        'season': (request_data or {}).get('season'),
        'days': (request_data or {}).get('days')
        or (request_data or {}).get('prediction_days')
        or (request_data or {}).get('timeframe'),
    }

    try:
        forecast_row = LoadForecast(
            location=location,
            forecast_datetime=datetime.now(),
            horizon_hours=horizon_hours,
            method=method,
            predicted_load_mw=float(predicted),
        )
        db.session.add(forecast_row)
        db.session.flush()

        audit_row = LoadForecastAudit(
            forecast_id=forecast_row.id,
            region=(location or 'default').strip().lower(),
            model_path=model_path,
            model_version=model_version,
            features_hash=hash_payload(features_payload),
            request_fingerprint=hash_payload(request_data or {}),
            actor_type=actor_type,
            actor_id=actor_id,
        )
        db.session.add(audit_row)
        db.session.commit()

        return {
            'forecast_id': forecast_row.id,
            'forecast_datetime': forecast_row.forecast_datetime.isoformat() if forecast_row.forecast_datetime else None,
            'horizon_hours': forecast_row.horizon_hours,
            'model_path': audit_row.model_path,
            'model_version': audit_row.model_version,
            'features_hash': audit_row.features_hash,
        }
    except Exception as exc:
        db.session.rollback()
        logger.warning('⚠️ Failed to persist forecast ledger entry: %s', exc)
        return None


# Lazy singleton for canary (experimental/shadow) model artifact
_CANARY_ELECTRICITY_MODEL = None


def get_trained_electricity_model():
    """Lazy import for the primary trained electricity model service."""
    try:
        from backend.services.primary_electricity_service import primary_electricity_model
        return primary_electricity_model
    except Exception as exc:
        logger.error(
            "⚡ Could not load primary_electricity_service: %s", exc
        )
        return None


def get_primary_electricity_model():
    """Return the primary electricity model service based on env-configured priority.

    ELECTRICITY_PRIMARY_SOURCE supports:
      - trained (default) — the main production artifact
      - canary            — experimental / shadow artifact
    """
    preferred = os.getenv("ELECTRICITY_PRIMARY_SOURCE", "trained").strip().lower()
    logger.debug("Electricity model selection: preferred=%s", preferred)

    def _is_ready(model):
        return model is not None and model.is_available()

    if preferred == "canary":
        canary = get_canary_electricity_model()
        trained = get_trained_electricity_model()

        if _is_ready(canary):
            return canary
        if _is_ready(trained):
            return trained
        return canary or trained

    trained = get_trained_electricity_model()
    if _is_ready(trained):
        return trained

    canary = get_canary_electricity_model()
    if _is_ready(canary):
        return canary
    return trained or canary


def get_canary_electricity_model():
    """Lazy model service for canary artifact side-by-side evaluation."""
    global _CANARY_ELECTRICITY_MODEL
    try:
        if _CANARY_ELECTRICITY_MODEL is None:
            from backend.services.electricity_model_service import ElectricityModelService

            canary_path = os.getenv('ELECTRICITY_CANARY_MODEL_PATH', 'data/electricity_load_model_v2.pkl')
            _CANARY_ELECTRICITY_MODEL = ElectricityModelService(pkl_path=canary_path)
        return _CANARY_ELECTRICITY_MODEL
    except Exception as exc:
        logger.error("⚡ Could not load canary electricity_model_service: %s", exc)
        return None


