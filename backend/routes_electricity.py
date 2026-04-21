"""Electricity/load forecast route registrations."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from flask import jsonify, session

from backend.auth_guard import require_auth
from backend.extensions import csrf
from backend.utils import is_truthy_env as _is_truthy_env

logger = logging.getLogger(__name__)


def _resolve_days_from_horizon(raw_horizon: Any) -> int:
    try:
        horizon_hours = float(raw_horizon) if raw_horizon is not None else 24.0
    except (TypeError, ValueError):
        horizon_hours = 24.0
    return int(max(1, min(14, round(horizon_hours / 24.0) or 1)))


def register_electricity_routes(
    api,
    *,
    get_primary_electricity_model: Callable[[], Any],
    get_canary_electricity_model: Callable[[], Any],
    get_trained_electricity_model: Callable[[], Any],
    persist_forecast_ledger_entry: Callable[..., Dict[str, Any] | None],
    record_electricity_prediction_observability: Callable[..., None],
    get_websocket_service: Optional[Callable[[], Any]] = None,
):
    """Register electricity model routes on the shared API blueprint."""

    def _predict_electricity_load(*, orchestrated: bool):
        """Shared request handler for direct and orchestrated electricity paths."""
        from flask import request
        from backend.prompt_security import security_guard

        data = request.get_json(silent=True) or {}

        location = str(data.get('location', 'Tokyo')).strip() or 'Tokyo'
        sec = security_guard.validate_location(location)
        if not sec.is_safe:
            return jsonify({'success': False, 'error': sec.rejection_reason}), 400
        location = sec.sanitized_input

        if data.get('days') is not None:
            try:
                days = max(1, min(int(data.get('days', 7)), 14))
            except (TypeError, ValueError):
                return jsonify({'success': False, 'error': 'days must be an integer between 1 and 14'}), 400
        else:
            days = _resolve_days_from_horizon(data.get('horizon_hours'))

        user_id = session.get('user_id')
        logger.info(
            'Electricity prediction request user_id=%s location=%s days=%s orchestrated=%s',
            user_id,
            location,
            days,
            orchestrated,
        )

        em = get_primary_electricity_model()
        if em is None:
            logger.error(
                'Electricity model unavailable for user_id=%s (service import failed)',
                user_id,
            )
            return jsonify({
                'success': False,
                'error': (
                    'Electricity model service is not available. Check model '
                    'artifact compatibility with current sklearn/joblib versions.'
                ),
            }), 503

        # --- Resolve real JMA weather features --------------------------------
        # Priority: user-provided request values > JMA live/cached > hardcoded defaults
        weather_source = 'defaults'
        jma_daily = None
        jma_base_features: dict = {}

        try:
            from backend.jma_weather_features import resolve_jma_daily_forecasts

            jma_result = resolve_jma_daily_forecasts(
                location=location,
                days=days,
                max_staleness_hours=float(os.getenv('JMA_STALENESS_HOURS', '2.0')),
            )
            if jma_result is not None:
                weather_source = jma_result.get('_weather_source', 'jma_live')
                jma_daily = jma_result.get('day_features')
                jma_base_features = jma_result.get('fallback_features') or {}
                logger.info(
                    'JMA weather resolved for %s: source=%s prefecture=%s days_available=%s',
                    location,
                    weather_source,
                    jma_result.get('_prefecture'),
                    jma_result.get('_forecast_count', 0),
                )
        except Exception as jma_exc:
            logger.debug('JMA weather feature resolution skipped: %s', jma_exc)

        # Build effective weather kwargs: request overrides JMA overrides defaults
        def _pick(key: str, jma_key: str, default: float) -> float:
            user_val = data.get(key)
            if user_val is not None:
                return float(user_val)
            jma_val = jma_base_features.get(jma_key)
            if jma_val is not None:
                if weather_source == 'defaults':
                    pass  # shouldn't happen, but guard
                else:
                    return float(jma_val)
            return default

        eff_temp = _pick('forecast_temp', 'forecast_temp', 20.0)
        eff_humidity = _pick('forecast_humidity', 'forecast_humidity', 65.0)
        eff_solar = _pick('forecast_solar', 'forecast_solar', 4.5)
        eff_wind = _pick('forecast_wind', 'forecast_wind', 6.0)
        eff_rain = _pick('forecast_rain', 'forecast_rain', 4.8)
        eff_cloud = _pick('forecast_cloud', 'forecast_cloud', 3.3)

        # If user explicitly provided any weather value, mark source accordingly
        user_provided_weather = any(
            data.get(k) is not None
            for k in ('forecast_temp', 'forecast_humidity', 'forecast_solar',
                      'forecast_wind', 'forecast_rain', 'forecast_cloud')
        )
        if user_provided_weather and weather_source != 'defaults':
            weather_source = weather_source + '+request_override'
        elif user_provided_weather:
            weather_source = 'request'

        websocket_service = None
        workflow_id = None
        if orchestrated and get_websocket_service is not None:
            try:
                websocket_service = get_websocket_service()
                if websocket_service and hasattr(websocket_service, 'start_workflow'):
                    workflow_id = websocket_service.start_workflow(
                        workflow_type='electricity_forecast',
                        params={'location': location, 'prediction_days': days},
                    )
            except Exception as ws_exc:
                logger.warning('WebSocket workflow setup skipped: %s', ws_exc)

        try:
            common_kwargs = {
                'location': location,
                'days': days,
                'forecast_temp': eff_temp,
                'forecast_humidity': eff_humidity,
                'forecast_solar': eff_solar,
                'forecast_wind': eff_wind,
                'forecast_rain': eff_rain,
                'forecast_cloud': eff_cloud,
                'season': data.get('season'),
                'is_holiday': int(data.get('is_holiday', 0)),
                'belnder_forecast': float(data.get('belnder_forecast', 1076.5)),
                'jma_daily_features': jma_daily,
            }

            if orchestrated and hasattr(em, 'predict_for_weather_orchestrated'):
                obs_service = None
                try:
                    from backend.ml_observability import observability as obs_service
                except Exception:
                    obs_service = None

                result = em.predict_for_weather_orchestrated(
                    **common_kwargs,
                    workflow_id=workflow_id,
                    websocket_service=websocket_service,
                    observability_service=obs_service,
                )
            else:
                result = em.predict_for_weather(**common_kwargs)

            default_method = 'electricity_model_primary'
            if result.get('success'):
                result['weather_source'] = weather_source
                model_type = str((result.get('model_info') or {}).get('model_type', '')).lower()

                if orchestrated:
                    if 'randomforest' in model_type:
                        result['method'] = 'electricity_model_rf_primary_orchestrated'
                    else:
                        result['method'] = 'electricity_model_primary_orchestrated'
                    default_method = 'electricity_model_primary_orchestrated'

                    if workflow_id:
                        result['workflow_id'] = workflow_id
                        result['websocket_enabled'] = True
                else:
                    if 'randomforest' in model_type:
                        result['method'] = 'electricity_model_rf_primary'
                    else:
                        result['method'] = 'electricity_model_primary'

                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method=result.get('method') or default_method,
                )
                if ledger_entry:
                    result.update(ledger_entry)

            record_electricity_prediction_observability(
                result=result,
                request_data=data,
                default_method=default_method,
            )

            if result.get('success'):
                logger.info(
                    'Electricity prediction success user_id=%s location=%s days=%s avg_mw=%s orchestrated=%s',
                    user_id,
                    location,
                    days,
                    result.get('predicted_avg_mw'),
                    orchestrated,
                )
            else:
                logger.error(
                    'Electricity prediction failed user_id=%s error=%s orchestrated=%s',
                    user_id,
                    result.get('error'),
                    orchestrated,
                )
                if orchestrated and websocket_service and workflow_id and hasattr(websocket_service, 'broadcast_error'):
                    try:
                        websocket_service.broadcast_error(workflow_id, str(result.get('error') or 'Prediction failed'))
                    except Exception:
                        pass

            return jsonify(result), 200 if result.get('success') else 500

        except Exception as e:
            logger.error('Electricity load prediction error: %s', e)
            if orchestrated and websocket_service and workflow_id and hasattr(websocket_service, 'broadcast_error'):
                try:
                    websocket_service.broadcast_error(workflow_id, f'Server error: {str(e)}')
                except Exception:
                    pass
            return jsonify({'success': False, 'error': str(e)}), 500

    @api.route('/forecast/electricity', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_electricity_load():
        """Alias endpoint; can opt into orchestration via env flag."""
        use_orchestration = _is_truthy_env('USE_LANGGRAPH_ORCHESTRATION', 'false')
        return _predict_electricity_load(orchestrated=use_orchestration)

    @api.route('/forecast/electricity-orchestrated', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_electricity_load_orchestrated():
        """Always-on LangGraph orchestration route for electricity forecasting."""
        return _predict_electricity_load(orchestrated=True)

    @api.route('/weather/predict-electricity', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_electricity_load():
        """Predict electricity load using the active primary model service."""
        return _predict_electricity_load(orchestrated=False)

    @api.route('/weather/electricity-model-status', methods=['GET'])
    @require_auth
    def electricity_model_status():
        """Return metadata for active primary/canary model services."""
        logger.debug('electricity_model_status endpoint called')
        trained = get_trained_electricity_model()
        canary = get_canary_electricity_model()

        payload = {
            'success': True,
            'primary_source': os.getenv('ELECTRICITY_PRIMARY_SOURCE', 'trained').strip().lower(),
        }

        if trained is not None:
            payload['trained_model'] = trained.get_model_info()
        else:
            payload['trained_model'] = {'available': False, 'error': 'Trained model service import failed'}

        if canary is not None:
            payload['canary_model'] = canary.get_model_info()
        else:
            payload['canary_model'] = {'available': False, 'error': 'Canary service import failed'}

        primary = get_primary_electricity_model()
        payload['primary'] = primary.get_model_info() if primary is not None else {
            'available': False,
            'error': 'No electricity model available',
        }

        return jsonify(payload), 200
