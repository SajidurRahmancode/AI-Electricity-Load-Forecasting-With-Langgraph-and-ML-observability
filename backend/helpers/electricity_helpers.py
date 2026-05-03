"""Electricity model helpers.

POC version: removed canary model system and PrimaryElectricityModelService
subclass. Path-search logic is now inline in get_primary_electricity_model().
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from backend.infrastructure.auth_guard import get_request_actor
from backend.models import db, LoadForecast, LoadForecastAudit
from backend.helpers.utils import as_float, as_int, hash_payload

logger = logging.getLogger(__name__)

# Ordered candidate paths — first existing file wins
_PKL_CANDIDATES = [
    "data/electricity_model_rf.pkl",
    "data/electricity_load_model_rf.pkl",
    "experiments/japan_existing_weather_electricity/electricity_model_rf.pkl",
]


def get_primary_electricity_model():
    """Return the primary electricity model service (searches candidate paths)."""
    try:
        from backend.services.electricity_model_service import ElectricityModelService

        resolved = _PKL_CANDIDATES[0]  # default
        for candidate in _PKL_CANDIDATES:
            if Path(candidate).exists():
                resolved = candidate
                break
        else:
            logger.warning("Electricity model artifact not found at any candidate path: %s", _PKL_CANDIDATES)

        model = ElectricityModelService(pkl_path=resolved)
        return model if model.is_available() else model  # return even if unavailable — caller handles
    except Exception as exc:
        logger.error("Could not load electricity model service: %s", exc)
        return None


def extract_predicted_load_mw(result: Dict[str, Any]) -> Optional[float]:
    """Extract predicted load (MW) from result dict."""
    if not isinstance(result, dict):
        return None
    for key in ('predicted_load_mw', 'predicted_avg_mw', 'forecast_load_mw'):
        value = as_float(result.get(key))
        if value is not None:
            return value
    return None


def infer_horizon_hours(request_data: Dict[str, Any], result: Dict[str, Any]) -> int:
    """Derive forecast horizon in hours from request or result; default 24."""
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
    """Persist forecast output for auditability."""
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
        'days': (request_data or {}).get('days') or (request_data or {}).get('prediction_days'),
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
        }
    except Exception as exc:
        db.session.rollback()
        logger.warning('Failed to persist forecast ledger entry: %s', exc)
        return None