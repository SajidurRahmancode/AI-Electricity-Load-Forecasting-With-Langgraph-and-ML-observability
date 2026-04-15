"""Forecast ingestion and health route registrations."""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from flask import jsonify, request
from sqlalchemy import func

from backend.auth_guard import require_auth, require_auth_or_service, get_request_actor
from backend.drift_alerter import drift_alerter
from backend.extensions import csrf
from backend.model_registry import normalize_region_slug
from backend.models import db, LoadForecast, ForecastActualLoadLink, ForecastHealthSnapshot

logger = logging.getLogger(__name__)


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_iso_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace('Z', '+00:00')).replace(tzinfo=None)
    except ValueError:
        return None


def _get_production_guards():
    """Return (guards_active, observability, rate_limiter)."""
    try:
        from backend.ml_observability import observability
        from backend.rate_limiter import rate_limiter
        return True, observability, rate_limiter
    except Exception as exc:
        logger.debug("Production guards unavailable: %s", exc)
        return False, None, None


# ---------------------------------------------------------------------------
# Helper functions (module-level so tests can monkeypatch them)
# ---------------------------------------------------------------------------

def _resolve_forecast_for_actual_submission(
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


def _get_actual_link_by_forecast_id(forecast_id: int):
    try:
        return ForecastActualLoadLink.query.filter_by(forecast_id=int(forecast_id)).first()
    except Exception as exc:
        logger.debug("_get_actual_link_by_forecast_id failed for id=%s: %s", forecast_id, exc)
        return None


def _persist_forecast_actual_link(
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


def _persist_forecast_health_snapshot(region: str, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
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


def _fetch_forecast_health_snapshots(region: str = 'all', limit: int = 50) -> List[Dict[str, Any]]:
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


def _parse_forecast_health_thresholds(args) -> Dict[str, float]:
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


def _build_forecast_health_status_flags(metrics: Dict[str, Any], thresholds: Dict[str, float]) -> Dict[str, Any]:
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


# ---------------------------------------------------------------------------
# Route registration
# ---------------------------------------------------------------------------

def register_forecast_routes(
    api,
    *,
    validate_service_replay_guard: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
    record_service_principal_audit: Callable[..., None],
):
    """Register forecast ingestion and health endpoints on the shared API blueprint."""

    @api.route('/forecast/actual-load', methods=['POST'])
    @csrf.exempt
    @require_auth_or_service(required_scope='actual-load:ingest')
    def forecast_submit_actual_load():
        """Submit actual load observations to close the forecast feedback loop."""
        logger.debug("forecast_submit_actual_load called")
        start_ts = time.time()
        actor = get_request_actor()
        service_rate_key = None
        replay_meta: Dict[str, Any] = {}

        def _audit_service(
            status_code: int,
            outcome: str,
            details: Optional[Dict[str, Any]] = None,
            *,
            replay_blocked: bool = False,
            rate_limited: bool = False,
        ):
            record_service_principal_audit(
                actor=actor,
                response_status=status_code,
                outcome=outcome,
                details=details,
                nonce=replay_meta.get('nonce'),
                request_timestamp=replay_meta.get('request_timestamp'),
                replay_blocked=replay_blocked,
                rate_limited=rate_limited,
                latency_ms=round((time.time() - start_ts) * 1000.0, 3),
            )

        production_guards, observability, rate_limiter = _get_production_guards()

        if not (production_guards and observability):
            _audit_service(503, 'observability_unavailable', {'error': 'Forecast observability unavailable'})
            return jsonify({
                'success': False,
                'error': 'Forecast observability is not available',
            }), 503

        data = request.get_json(silent=True) or {}

        if actor.get('actor_type') == 'service_account':
            service_name = str(actor.get('service_name') or 'unknown_service').strip()
            service_rate_key = f'service:{service_name}'
            if production_guards and rate_limiter:
                allowed, rl_info = rate_limiter.check(service_rate_key, 'service_ingestion')
                if not allowed:
                    _audit_service(429, 'rate_limited', rl_info, rate_limited=True)
                    return jsonify({'success': False, **rl_info}), 429

            replay_meta = validate_service_replay_guard(actor, data)
            if not replay_meta.get('success'):
                code = int(replay_meta.get('status_code') or 400)
                _audit_service(
                    code,
                    'replay_validation_failed',
                    {'error': replay_meta.get('error')},
                    replay_blocked=(code == 409),
                )
                return jsonify({
                    'success': False,
                    'error': replay_meta.get('error') or 'Replay validation failed',
                }), code

        region = str(data.get('region') or data.get('location') or 'default').strip() or 'default'

        try:
            actual_load = _as_float(data.get('actual_load_mw'))
            if actual_load is None or actual_load <= 0:
                _audit_service(400, 'validation_failed', {'error': 'actual_load_mw must be positive'})
                return jsonify({
                    'success': False,
                    'error': 'actual_load_mw must be a positive numeric value',
                }), 400

            resolution = _resolve_forecast_for_actual_submission(data, region)
            if not resolution.get('success'):
                code = int(resolution.get('status_code') or 400)
                _audit_service(code, 'forecast_resolution_failed', {'error': resolution.get('error')})
                return jsonify({
                    'success': False,
                    'error': resolution.get('error') or 'Unable to resolve forecast record',
                }), code

            forecast_row = resolution['record']
            forecast_id = int(forecast_row.id)
            resolved_predicted = _as_float(forecast_row.predicted_load_mw)
            if resolved_predicted is None:
                _audit_service(500, 'resolved_prediction_invalid', {'forecast_id': forecast_id})
                return jsonify({
                    'success': False,
                    'error': 'Resolved forecast has invalid predicted_load_mw',
                }), 500

            provided_predicted = _as_float(data.get('predicted_load_mw'))
            if provided_predicted is not None and abs(provided_predicted - resolved_predicted) > 1e-6:
                _audit_service(409, 'prediction_mismatch', {'forecast_id': forecast_id})
                return jsonify({
                    'success': False,
                    'error': 'predicted_load_mw does not match resolved forecast prediction',
                    'forecast_id': forecast_id,
                    'resolved_predicted_load_mw': resolved_predicted,
                }), 409

            existing_link = _get_actual_link_by_forecast_id(forecast_id)
            if existing_link is not None:
                _audit_service(409, 'already_linked', {'forecast_id': forecast_id}, replay_blocked=False)
                return jsonify({
                    'success': False,
                    'error': 'Forecast already has an attached actual load',
                    'forecast_id': forecast_id,
                    'existing_link': existing_link.to_dict(),
                }), 409

            high_load_quantile = _as_float(data.get('high_load_quantile'))
            window_size = data.get('window_size', 200)
            try:
                window_size = int(window_size)
            except (TypeError, ValueError):
                window_size = 200

            features = data.get('features') if isinstance(data.get('features'), dict) else {
                'forecast_temp': data.get('forecast_temp'),
                'forecast_humidity': data.get('forecast_humidity'),
                'forecast_solar': data.get('forecast_solar'),
                'forecast_wind': data.get('forecast_wind'),
                'forecast_rain': data.get('forecast_rain'),
                'forecast_cloud': data.get('forecast_cloud'),
                'is_holiday': data.get('is_holiday'),
                'days': data.get('days'),
            }

            region = normalize_region_slug(forecast_row.location or region)

            submission = observability.record_actual_load_observation(
                region=region,
                actual_load_mw=actual_load,
                predicted_load_mw=resolved_predicted,
                forecast_id=forecast_id,
                forecast_datetime=forecast_row.forecast_datetime.isoformat() if forecast_row.forecast_datetime else None,
                horizon_hours=int(forecast_row.horizon_hours or 24),
                method='forecast_actual_ingestion',
                features=features,
                degraded_mode=bool(data.get('degraded_mode')),
            )

            if not submission.get('success'):
                _audit_service(400, 'submission_failed', {'submission': submission})
                return jsonify(submission), 400

            link_payload = _persist_forecast_actual_link(
                forecast_row=forecast_row,
                actual_load_mw=float(actual_load),
                match_method=resolution.get('match_method') or 'forecast_id',
                matcher_inputs=resolution.get('matcher_inputs') or {},
            )

            metrics = observability.compute_forecast_health_metrics(
                region=submission.get('region', region),
                window_size=window_size,
                high_load_quantile=high_load_quantile if high_load_quantile is not None else 0.90,
            )
            snapshot = _persist_forecast_health_snapshot(submission.get('region', region), metrics)

            _audit_service(200, 'ingestion_success', {'forecast_id': forecast_id, 'link_persisted': bool(link_payload)})
            return jsonify({
                'success': True,
                'forecast_id': forecast_id,
                'match_method': resolution.get('match_method') or 'forecast_id',
                'submission': submission,
                'forecast_actual_link': link_payload,
                'link_persisted': bool(link_payload),
                'forecast_health': metrics,
                'snapshot': snapshot,
            }), 200
        finally:
            if service_rate_key and production_guards and rate_limiter:
                try:
                    rate_limiter.release(service_rate_key)
                except Exception:
                    pass

    @api.route('/forecast/health', methods=['GET'])
    @require_auth
    def forecast_health_status():
        """Return current business forecast quality metrics and recent snapshots."""
        production_guards, observability, _rl = _get_production_guards()

        if not (production_guards and observability):
            return jsonify({
                'success': False,
                'error': 'Forecast observability is not available',
            }), 503

        region = request.args.get('region', 'all')
        window_size = request.args.get('window_size', 200)
        high_load_quantile = request.args.get('high_load_quantile', 0.90)
        snapshot_limit = request.args.get('snapshot_limit', 50)
        max_age_hours = request.args.get('max_age_hours')

        try:
            window_size = int(window_size)
        except (TypeError, ValueError):
            window_size = 200

        try:
            high_load_quantile = float(high_load_quantile)
        except (TypeError, ValueError):
            high_load_quantile = 0.90

        try:
            snapshot_limit = int(snapshot_limit)
        except (TypeError, ValueError):
            snapshot_limit = 50

        try:
            max_age_hours = float(max_age_hours) if max_age_hours is not None else None
        except (TypeError, ValueError):
            max_age_hours = None

        thresholds = _parse_forecast_health_thresholds(request.args)

        metrics = observability.compute_forecast_health_metrics(
            region=region,
            window_size=window_size,
            high_load_quantile=high_load_quantile,
            max_age_hours=max_age_hours,
        )
        status_flags = _build_forecast_health_status_flags(metrics, thresholds)
        drift_alerter.check_and_alert(region, status_flags)
        if isinstance(metrics, dict):
            metrics['status_flags'] = status_flags
            metrics['alert_thresholds'] = thresholds

        snapshots = _fetch_forecast_health_snapshots(
            region=region,
            limit=snapshot_limit,
        )

        return jsonify({
            'success': True,
            'region': normalize_region_slug(region) if (region or '').strip().lower() != 'all' else 'all',
            'forecast_health': metrics,
            'status_flags': status_flags,
            'alert_thresholds': thresholds,
            'snapshots': snapshots,
            'snapshot_count': len(snapshots),
            'generated_at': datetime.now().isoformat(),
        }), 200

    @api.route('/forecast/alert-config', methods=['GET'])
    @require_auth
    def forecast_alert_config():
        """Return current drift alerting configuration and recent alert history."""
        config = drift_alerter.get_config()
        return jsonify({
            'success': True,
            **config,
            'generated_at': datetime.now().isoformat(),
        }), 200
