"""Forecast ingestion and health route registrations."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from flask import jsonify, request

from backend.infrastructure.auth_guard import require_auth, require_auth_or_service, get_request_actor
from backend.infrastructure.drift_alerter import drift_alerter
from backend.extensions import csrf
from backend.ml.model_registry import normalize_region_slug
from backend.models import db
from backend.helpers.utils import as_float as _as_float, get_production_guards as _get_guards_dict
from backend.helpers import forecast_helpers as _fh

logger = logging.getLogger(__name__)


def _get_production_guards():
    """Return (guards_active, observability, rate_limiter)."""
    g = _get_guards_dict()
    return g['active'], g['observability'], g['rate_limiter']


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

            resolution = _fh.resolve_forecast_for_actual_submission(data, region)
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

            existing_link = _fh.get_actual_link_by_forecast_id(forecast_id)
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

            link_payload = _fh.persist_forecast_actual_link(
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
            snapshot = _fh.persist_forecast_health_snapshot(submission.get('region', region), metrics)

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

        thresholds = _fh.parse_forecast_health_thresholds(request.args)

        metrics = observability.compute_forecast_health_metrics(
            region=region,
            window_size=window_size,
            high_load_quantile=high_load_quantile,
            max_age_hours=max_age_hours,
        )
        status_flags = _fh.build_forecast_health_status_flags(metrics, thresholds)
        drift_alerter.check_and_alert(region, status_flags)
        if isinstance(metrics, dict):
            metrics['status_flags'] = status_flags
            metrics['alert_thresholds'] = thresholds

        snapshots = _fh.fetch_forecast_health_snapshots(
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
