"""Forecast ingestion and health helper functions.

Pure logic + DB queries extracted from routes_forecast.py.
No Flask route registration — these are called by register_forecast_routes().
"""

from __future__ import annotations

import json
import logging
import os
from datetime import timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import func

from backend.infrastructure.auth_guard import get_request_actor
from backend.ml.model_registry import normalize_region_slug
from backend.models import db, LoadForecast, ForecastActualLoadLink, ForecastHealthSnapshot
from backend.helpers.utils import as_float, as_int, as_iso_datetime

logger = logging.getLogger(__name__)

_as_float = as_float
_as_int = as_int
_as_iso_datetime = as_iso_datetime


def resolve_forecast_for_actual_submission(
    payload: Dict[str, Any],
    region_hint: str,
) -> Dict[str, Any]:
    """Resolve a forecast row deterministically via forecast_id or composite key."""
    forecast_id = _as_int((payload or {}).get('forecast_id'))
    if forecast_id is not None:
        forecast_row = db.session.get(LoadForecast, forecast_id)
        if forecast_row is None:
            return {
                'success': False,
                'status_code': 404,
                'error': f'forecast_id {forecast_id} was not found',
            }
        return {
            'success': True,
            'record': forecast_row,
            'match_method': 'forecast_id',
            'matcher_inputs': {'forecast_id': forecast_id},
        }

    composite_dt = _as_iso_datetime((payload or {}).get('forecast_datetime'))
    horizon_hours = _as_int((payload or {}).get('horizon_hours'))

    if composite_dt is None or horizon_hours is None:
        return {
            'success': False,
            'status_code': 400,
            'error': (
                'Provide forecast_id or all composite keys: '
                'region, forecast_datetime, horizon_hours'
            ),
        }

    region_raw_lower = (region_hint or '').strip().lower() or 'default'
    region_slug = normalize_region_slug(region_hint)
    region_candidates = [region_raw_lower]
    if region_slug not in region_candidates:
        region_candidates.append(region_slug)

    rows = (
        LoadForecast.query
        .filter(func.lower(LoadForecast.location).in_(region_candidates))
        .filter(LoadForecast.horizon_hours == horizon_hours)
        .filter(
            LoadForecast.forecast_datetime >= (composite_dt - timedelta(minutes=1)),
            LoadForecast.forecast_datetime <= (composite_dt + timedelta(minutes=1)),
        )
        .order_by(LoadForecast.forecast_datetime.desc())
        .limit(2)
        .all()
    )

    if not rows:
        return {
            'success': False,
            'status_code': 404,
            'error': 'No forecast matched region + forecast_datetime + horizon_hours',
        }
    if len(rows) > 1:
        return {
            'success': False,
            'status_code': 409,
            'error': 'Ambiguous forecast match for provided composite key',
        }

    return {
        'success': True,
        'record': rows[0],
        'match_method': 'composite_key',
        'matcher_inputs': {
            'region': region_slug,
            'forecast_datetime': composite_dt.isoformat(),
            'horizon_hours': horizon_hours,
        },
    }


def get_actual_link_by_forecast_id(forecast_id: int):
    try:
        return ForecastActualLoadLink.query.filter_by(forecast_id=int(forecast_id)).first()
    except Exception as exc:
        logger.debug("get_actual_link_by_forecast_id failed for id=%s: %s", forecast_id, exc)
        return None


def persist_forecast_actual_link(
    forecast_row,
    actual_load_mw: float,
    match_method: str,
    matcher_inputs: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    predicted = _as_float(forecast_row.predicted_load_mw)
    actual = _as_float(actual_load_mw)
    if predicted is None or actual is None or actual <= 0:
        return None

    try:
        actor = get_request_actor()
        actor_type = str(actor.get('actor_type') or 'session_user')

        row = ForecastActualLoadLink(
            forecast_id=forecast_row.id,
            region=normalize_region_slug(forecast_row.location),
            forecast_datetime=forecast_row.forecast_datetime,
            horizon_hours=int(forecast_row.horizon_hours or 24),
            predicted_load_mw=float(predicted),
            actual_load_mw=float(actual),
            error_pct=round(abs(actual - predicted) / actual, 6),
            match_method=match_method,
            matcher_inputs_json=json.dumps(matcher_inputs or {}, sort_keys=True),
            ingested_by=actor_type,
            ingested_by_id=_as_int(actor.get('actor_id')),
        )
        db.session.add(row)
        db.session.commit()
        return row.to_dict()
    except Exception as exc:
        db.session.rollback()
        logger.warning('Failed to persist forecast actual link: %s', exc)
        return None


def persist_forecast_health_snapshot(region: str, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Persist a forecast health metrics snapshot for historical trend tracking."""
    if not metrics or not metrics.get('available'):
        return None

    try:
        snapshot = ForecastHealthSnapshot(
            region=normalize_region_slug(region) if (region or '').strip().lower() != 'all' else 'all',
            sample_count=int(metrics.get('sample_count') or 0),
            high_load_threshold_mw=_as_float(metrics.get('high_load_threshold_mw')),
            peak_error_pct=_as_float(metrics.get('peak_error_pct')),
            bias_mw=_as_float(metrics.get('bias_mw')),
            bias_pct=_as_float(metrics.get('bias_pct')),
            high_load_miss_rate_pct=_as_float(metrics.get('high_load_miss_rate_pct')),
            mape_pct=_as_float(metrics.get('mape_pct')),
            rmse_mw=_as_float(metrics.get('rmse_mw')),
        )
        db.session.add(snapshot)
        db.session.commit()
        return snapshot.to_dict()
    except Exception as exc:
        db.session.rollback()
        logger.warning('Failed to persist forecast health snapshot: %s', exc)
        return None


def fetch_forecast_health_snapshots(region: str = 'all', limit: int = 50) -> List[Dict[str, Any]]:
    """Read recent snapshot history for the forecast health endpoint."""
    safe_limit = max(1, min(int(limit or 50), 200))
    query = ForecastHealthSnapshot.query

    region_key = normalize_region_slug(region) if (region or '').strip().lower() != 'all' else 'all'
    if region_key != 'all':
        query = query.filter_by(region=region_key)

    rows = (
        query.order_by(ForecastHealthSnapshot.captured_at.desc())
        .limit(safe_limit)
        .all()
    )
    return [row.to_dict() for row in rows]


def parse_forecast_health_thresholds(args) -> Dict[str, float]:
    """Parse alert thresholds from query params with environment defaults."""

    def _value(arg_key: str, env_key: str, default: float) -> float:
        raw = args.get(arg_key)
        if raw is None:
            raw = os.getenv(env_key)
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            parsed = float(default)
        return max(parsed, 0.0)

    def _value_int(arg_key: str, env_key: str, default: int) -> int:
        raw = args.get(arg_key)
        if raw is None:
            raw = os.getenv(env_key)
        try:
            parsed = int(raw)
        except (TypeError, ValueError):
            parsed = int(default)
        return max(parsed, 1)

    return {
        'high_load_miss_rate_pct': _value(
            'high_load_miss_rate_alert_pct',
            'FORECAST_HEALTH_ALERT_HIGH_LOAD_MISS_RATE_PCT',
            15.0,
        ),
        'peak_error_pct': _value(
            'peak_error_alert_pct',
            'FORECAST_HEALTH_ALERT_PEAK_ERROR_PCT',
            12.0,
        ),
        'abs_bias_pct': _value(
            'abs_bias_alert_pct',
            'FORECAST_HEALTH_ALERT_ABS_BIAS_PCT',
            8.0,
        ),
        'mape_pct': _value(
            'mape_alert_pct',
            'FORECAST_HEALTH_ALERT_MAPE_PCT',
            10.0,
        ),
        'degraded_share_pct': _value(
            'degraded_share_alert_pct',
            'FORECAST_HEALTH_ALERT_DEGRADED_SHARE_PCT',
            25.0,
        ),
        'min_sample_count': _value_int(
            'min_sample_count_alert',
            'FORECAST_HEALTH_ALERT_MIN_SAMPLE_COUNT',
            20,
        ),
    }


def build_forecast_health_status_flags(metrics: Dict[str, Any], thresholds: Dict[str, float]) -> Dict[str, Any]:
    """Build alert flags from current metrics against configured thresholds."""
    available = bool(metrics.get('available')) if isinstance(metrics, dict) else False
    if not available:
        return {
            'available': False,
            'overall_status': 'insufficient_data',
            'has_alerts': False,
            'active_alerts': [],
            'flags': {
                'high_load_miss_rate_alert': False,
                'peak_error_alert': False,
                'abs_bias_alert': False,
                'mape_alert': False,
                'degraded_share_alert': False,
                'low_sample_count_alert': True,
            },
        }

    sample_count = int(metrics.get('sample_count') or 0)

    miss_rate = _as_float(metrics.get('high_load_miss_rate_pct')) or 0.0
    peak_error = _as_float(metrics.get('peak_error_pct')) or 0.0
    bias_pct = abs(_as_float(metrics.get('bias_pct')) or 0.0)
    mape_pct = _as_float(metrics.get('mape_pct')) or 0.0
    degraded_share = _as_float(metrics.get('degraded_share_pct')) or 0.0
    high_load_insufficient = bool(metrics.get('high_load_insufficient_sample'))

    flags = {
        'high_load_miss_rate_alert': miss_rate > thresholds['high_load_miss_rate_pct'] and not high_load_insufficient,
        'peak_error_alert': peak_error > thresholds['peak_error_pct'],
        'abs_bias_alert': bias_pct > thresholds['abs_bias_pct'],
        'mape_alert': mape_pct > thresholds['mape_pct'],
        'degraded_share_alert': degraded_share > thresholds['degraded_share_pct'],
        'low_sample_count_alert': sample_count < int(thresholds['min_sample_count']),
    }

    active_alerts = [name for name, value in flags.items() if value]

    severity_count = sum(
        1 for key, value in flags.items() if value and key != 'low_sample_count_alert'
    )
    if severity_count >= 2:
        overall_status = 'critical'
    elif severity_count == 1 or flags['low_sample_count_alert']:
        overall_status = 'warning'
    else:
        overall_status = 'ok'

    return {
        'available': True,
        'overall_status': overall_status,
        'has_alerts': bool(active_alerts),
        'active_alerts': active_alerts,
        'flags': flags,
    }
