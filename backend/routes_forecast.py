"""Forecast ingestion and health route registrations extracted from routes.py."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from flask import jsonify, request
from sqlalchemy import func

from backend.model_registry import normalize_region_slug


def register_forecast_routes(
    api,
    *,
    csrf,
    require_auth,
    require_auth_or_service,
    logger,
    db,
    get_request_actor: Callable[[], Dict[str, Any]],
    get_production_guards: Callable[[], bool],
    get_observability: Callable[[], Any],
    get_rate_limiter: Callable[[], Any],
    validate_service_replay_guard: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
    record_service_principal_audit: Callable[..., None],
    as_float: Callable[[Any], Optional[float]],
    as_int: Callable[[Any], Optional[int]],
    as_iso_datetime: Callable[[Any], Optional[datetime]],
    get_load_forecast_model: Callable[[], Any],
    get_forecast_actual_link_model: Callable[[], Any],
    get_forecast_health_snapshot_model: Callable[[], Any],
    resolve_forecast_for_actual_submission: Optional[Callable[[Dict[str, Any], str], Dict[str, Any]]] = None,
    get_actual_link_by_forecast_id: Optional[Callable[[int], Any]] = None,
    persist_forecast_actual_link: Optional[Callable[..., Optional[Dict[str, Any]]]] = None,
    persist_forecast_health_snapshot: Optional[Callable[[str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    fetch_forecast_health_snapshots: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
    parse_forecast_health_thresholds: Optional[Callable[[Any], Dict[str, float]]] = None,
    build_forecast_health_status_flags: Optional[Callable[[Dict[str, Any], Dict[str, float]], Dict[str, Any]]] = None,
):
    """Register forecast ingestion and health endpoints on the shared API blueprint."""

    def _resolve_forecast_for_actual_submission(
        payload: Dict[str, Any],
        region_hint: str,
    ) -> Dict[str, Any]:
        """Resolve a forecast row deterministically via forecast_id or composite key."""
        load_forecast_model = get_load_forecast_model()

        forecast_id = as_int((payload or {}).get('forecast_id'))
        if forecast_id is not None:
            forecast_row = db.session.get(load_forecast_model, forecast_id)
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

        composite_dt = as_iso_datetime((payload or {}).get('forecast_datetime'))
        horizon_hours = as_int((payload or {}).get('horizon_hours'))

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
            load_forecast_model.query
            .filter(func.lower(load_forecast_model.location).in_(region_candidates))
            .filter(load_forecast_model.horizon_hours == horizon_hours)
            .filter(
                load_forecast_model.forecast_datetime >= (composite_dt - timedelta(minutes=1)),
                load_forecast_model.forecast_datetime <= (composite_dt + timedelta(minutes=1)),
            )
            .order_by(load_forecast_model.forecast_datetime.desc())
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
        forecast_actual_link_model = get_forecast_actual_link_model()
        try:
            return forecast_actual_link_model.query.filter_by(forecast_id=int(forecast_id)).first()
        except Exception:
            return None

    def _persist_forecast_actual_link(
        forecast_row,
        actual_load_mw: float,
        match_method: str,
        matcher_inputs: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        forecast_actual_link_model = get_forecast_actual_link_model()

        predicted = as_float(forecast_row.predicted_load_mw)
        actual = as_float(actual_load_mw)
        if predicted is None or actual is None or actual <= 0:
            return None

        try:
            actor = get_request_actor()
            actor_type = str(actor.get('actor_type') or 'session_user')

            row = forecast_actual_link_model(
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
                ingested_by_id=as_int(actor.get('actor_id')),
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
        forecast_health_snapshot_model = get_forecast_health_snapshot_model()
        if not metrics or not metrics.get('available'):
            return None

        try:
            snapshot = forecast_health_snapshot_model(
                region=(region or 'all').strip().lower(),
                sample_count=int(metrics.get('sample_count') or 0),
                high_load_threshold_mw=as_float(metrics.get('high_load_threshold_mw')),
                peak_error_pct=as_float(metrics.get('peak_error_pct')),
                bias_mw=as_float(metrics.get('bias_mw')),
                bias_pct=as_float(metrics.get('bias_pct')),
                high_load_miss_rate_pct=as_float(metrics.get('high_load_miss_rate_pct')),
                mape_pct=as_float(metrics.get('mape_pct')),
                rmse_mw=as_float(metrics.get('rmse_mw')),
            )
            db.session.add(snapshot)
            db.session.commit()
            return snapshot.to_dict()
        except Exception as exc:
            db.session.rollback()
            logger.warning('Failed to persist forecast health snapshot: %s', exc)
            return None

    def _fetch_forecast_health_snapshots(region: str = 'all', limit: int = 20) -> List[Dict[str, Any]]:
        """Read recent snapshot history for the forecast health endpoint."""
        forecast_health_snapshot_model = get_forecast_health_snapshot_model()
        safe_limit = max(1, min(int(limit or 20), 200))
        query = forecast_health_snapshot_model.query

        region_key = (region or 'all').strip().lower()
        if region_key != 'all':
            query = query.filter_by(region=region_key)

        rows = (
            query.order_by(forecast_health_snapshot_model.captured_at.desc())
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

        miss_rate = as_float(metrics.get('high_load_miss_rate_pct')) or 0.0
        peak_error = as_float(metrics.get('peak_error_pct')) or 0.0
        bias_pct = abs(as_float(metrics.get('bias_pct')) or 0.0)
        mape_pct = as_float(metrics.get('mape_pct')) or 0.0
        degraded_share = as_float(metrics.get('degraded_share_pct')) or 0.0

        flags = {
            'high_load_miss_rate_alert': miss_rate > thresholds['high_load_miss_rate_pct'],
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

    @api.route('/forecast/actual-load', methods=['POST'])
    @csrf.exempt
    @require_auth_or_service(required_scope='actual-load:ingest')
    def forecast_submit_actual_load():
        """Submit actual load observations to close the forecast feedback loop."""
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

        production_guards = bool(get_production_guards())
        observability = get_observability()
        rate_limiter = get_rate_limiter()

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
            actual_load = as_float(data.get('actual_load_mw'))
            if actual_load is None or actual_load <= 0:
                _audit_service(400, 'validation_failed', {'error': 'actual_load_mw must be positive'})
                return jsonify({
                    'success': False,
                    'error': 'actual_load_mw must be a positive numeric value',
                }), 400

            resolution = resolve_forecast_for_actual_submission_fn(data, region)
            if not resolution.get('success'):
                code = int(resolution.get('status_code') or 400)
                _audit_service(code, 'forecast_resolution_failed', {'error': resolution.get('error')})
                return jsonify({
                    'success': False,
                    'error': resolution.get('error') or 'Unable to resolve forecast record',
                }), code

            forecast_row = resolution['record']
            forecast_id = int(forecast_row.id)
            resolved_predicted = as_float(forecast_row.predicted_load_mw)
            if resolved_predicted is None:
                _audit_service(500, 'resolved_prediction_invalid', {'forecast_id': forecast_id})
                return jsonify({
                    'success': False,
                    'error': 'Resolved forecast has invalid predicted_load_mw',
                }), 500

            provided_predicted = as_float(data.get('predicted_load_mw'))
            if provided_predicted is not None and abs(provided_predicted - resolved_predicted) > 1e-6:
                _audit_service(409, 'prediction_mismatch', {'forecast_id': forecast_id})
                return jsonify({
                    'success': False,
                    'error': 'predicted_load_mw does not match resolved forecast prediction',
                    'forecast_id': forecast_id,
                    'resolved_predicted_load_mw': resolved_predicted,
                }), 409

            existing_link = get_actual_link_by_forecast_id_fn(forecast_id)
            if existing_link is not None:
                _audit_service(409, 'already_linked', {'forecast_id': forecast_id}, replay_blocked=False)
                return jsonify({
                    'success': False,
                    'error': 'Forecast already has an attached actual load',
                    'forecast_id': forecast_id,
                    'existing_link': existing_link.to_dict(),
                }), 409

            high_load_quantile = as_float(data.get('high_load_quantile'))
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

            link_payload = persist_forecast_actual_link_fn(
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
            snapshot = persist_forecast_health_snapshot_fn(submission.get('region', region), metrics)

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
        production_guards = bool(get_production_guards())
        observability = get_observability()

        if not (production_guards and observability):
            return jsonify({
                'success': False,
                'error': 'Forecast observability is not available',
            }), 503

        region = request.args.get('region', 'all')
        window_size = request.args.get('window_size', 200)
        high_load_quantile = request.args.get('high_load_quantile', 0.90)
        snapshot_limit = request.args.get('snapshot_limit', 20)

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
            snapshot_limit = 20

        thresholds = parse_forecast_health_thresholds_fn(request.args)

        metrics = observability.compute_forecast_health_metrics(
            region=region,
            window_size=window_size,
            high_load_quantile=high_load_quantile,
        )
        status_flags = build_forecast_health_status_flags_fn(metrics, thresholds)
        if isinstance(metrics, dict):
            metrics['status_flags'] = status_flags
            metrics['alert_thresholds'] = thresholds

        snapshots = fetch_forecast_health_snapshots_fn(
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

    resolve_forecast_for_actual_submission_fn = (
        resolve_forecast_for_actual_submission or _resolve_forecast_for_actual_submission
    )
    get_actual_link_by_forecast_id_fn = (
        get_actual_link_by_forecast_id or _get_actual_link_by_forecast_id
    )
    persist_forecast_actual_link_fn = (
        persist_forecast_actual_link or _persist_forecast_actual_link
    )
    persist_forecast_health_snapshot_fn = (
        persist_forecast_health_snapshot or _persist_forecast_health_snapshot
    )
    fetch_forecast_health_snapshots_fn = (
        fetch_forecast_health_snapshots or _fetch_forecast_health_snapshots
    )
    parse_forecast_health_thresholds_fn = (
        parse_forecast_health_thresholds or _parse_forecast_health_thresholds
    )
    build_forecast_health_status_flags_fn = (
        build_forecast_health_status_flags or _build_forecast_health_status_flags
    )

    return {
        '_resolve_forecast_for_actual_submission': _resolve_forecast_for_actual_submission,
        '_get_actual_link_by_forecast_id': _get_actual_link_by_forecast_id,
        '_persist_forecast_actual_link': _persist_forecast_actual_link,
        '_persist_forecast_health_snapshot': _persist_forecast_health_snapshot,
        '_fetch_forecast_health_snapshots': _fetch_forecast_health_snapshots,
        '_parse_forecast_health_thresholds': _parse_forecast_health_thresholds,
        '_build_forecast_health_status_flags': _build_forecast_health_status_flags,
        'forecast_submit_actual_load': forecast_submit_actual_load,
        'forecast_health_status': forecast_health_status,
    }
