"""Electricity/load forecast route registrations.

POC version: two POST endpoints (orchestrated + direct) and one GET status.
Removed: canary model, prompt security guard, third redundant route alias.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Callable, Dict

from flask import jsonify, session

from backend.infrastructure.auth_guard import require_auth
from backend.extensions import csrf

logger = logging.getLogger(__name__)


def _resolve_days_from_horizon(raw_horizon: Any) -> int:
    """Convert horizon hours to days, clamped to [1, 14]."""
    try:
        horizon_hours = float(raw_horizon) if raw_horizon is not None else 24.0
    except (TypeError, ValueError):
        horizon_hours = 24.0
    return int(max(1, min(14, round(horizon_hours / 24.0) or 1)))


def register_electricity_routes(
    api,
    *,
    get_primary_electricity_model: Callable[[], Any],
    persist_forecast_ledger_entry: Callable[..., Dict[str, Any] | None],
):
    """Register electricity forecast routes on the API blueprint."""

    def _predict_electricity_load(*, orchestrated: bool):
        """Core prediction handler shared by all electricity forecast endpoints."""
        from flask import request

        data = request.get_json(silent=True) or {}

        # Location — basic sanitization only (no prompt security for POC)
        location = str(data.get('location', 'Tokyo')).strip() or 'Tokyo'
        # Strip non-alphanumeric characters (basic safety)
        import re
        location = re.sub(r'[^a-zA-Z0-9\s,\-\.\(\)/]', '', location).strip() or 'Tokyo'

        # Resolve forecast horizon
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
            user_id, location, days, orchestrated,
        )

        # Load primary model service
        em = get_primary_electricity_model()
        if em is None:
            return jsonify({
                'success': False,
                'error': 'Electricity model service is not available.',
            }), 503

        # Resolve JMA weather features (3-tier priority)
        weather_source = 'defaults'
        jma_daily = None
        jma_base_features: dict = {}

        try:
            from backend.infrastructure.jma_weather_features import resolve_jma_daily_forecasts

            jma_result = resolve_jma_daily_forecasts(
                location=location,
                days=days,
                max_staleness_hours=float(os.getenv('JMA_STALENESS_HOURS', '2.0')),
            )
            if jma_result is not None:
                weather_source = jma_result.get('_weather_source', 'jma_live')
                jma_daily = jma_result.get('day_features')
                jma_base_features = jma_result.get('fallback_features') or {}
        except Exception as jma_exc:
            logger.debug('JMA weather feature resolution skipped: %s', jma_exc)

        def _pick(key: str, jma_key: str, default: float) -> float:
            user_val = data.get(key)
            if user_val is not None:
                return float(user_val)
            jma_val = jma_base_features.get(jma_key)
            if jma_val is not None and weather_source != 'defaults':
                return float(jma_val)
            return default

        eff_temp = _pick('forecast_temp', 'forecast_temp', 20.0)
        eff_humidity = _pick('forecast_humidity', 'forecast_humidity', 65.0)
        eff_solar = _pick('forecast_solar', 'forecast_solar', 4.5)
        eff_wind = _pick('forecast_wind', 'forecast_wind', 6.0)
        eff_rain = _pick('forecast_rain', 'forecast_rain', 4.8)
        eff_cloud = _pick('forecast_cloud', 'forecast_cloud', 3.3)

        # Invoke model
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
                    from backend.infrastructure.ml_observability import observability as obs_service
                except Exception:
                    obs_service = None

                result = em.predict_for_weather_orchestrated(
                    **common_kwargs,
                    observability_service=obs_service,
                )
            else:
                result = em.predict_for_weather(**common_kwargs)

            # Tag method
            default_method = 'electricity_model_primary'
            if result.get('success'):
                result['weather_source'] = weather_source
                model_type = str((result.get('model_info') or {}).get('model_type', '')).lower()

                if orchestrated:
                    result['method'] = (
                        'electricity_model_rf_primary_orchestrated'
                        if 'randomforest' in model_type
                        else 'electricity_model_primary_orchestrated'
                    )
                    default_method = 'electricity_model_primary_orchestrated'
                else:
                    result['method'] = (
                        'electricity_model_rf_primary'
                        if 'randomforest' in model_type
                        else 'electricity_model_primary'
                    )

                # Persist to ledger
                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method=result.get('method') or default_method,
                )
                if ledger_entry:
                    result.update(ledger_entry)

            return jsonify(result), 200 if result.get('success') else 500

        except Exception as e:
            logger.error('Electricity load prediction error: %s', e)
            return jsonify({'success': False, 'error': str(e)}), 500

    # --- Routes ---

    @api.route('/forecast/electricity-orchestrated', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_electricity_load_orchestrated():
        """LangGraph orchestrated forecast — main POC endpoint."""
        return _predict_electricity_load(orchestrated=True)

    # Keep /forecast/electricity as alias for frontend compatibility
    @api.route('/forecast/electricity', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_electricity_load():
        """Alias for orchestrated endpoint (frontend compatibility)."""
        return _predict_electricity_load(orchestrated=True)

    @api.route('/electricity/model-status', methods=['GET'])
    @require_auth
    def electricity_model_status():
        """Model availability and metadata."""
        primary = get_primary_electricity_model()
        payload = {
            'success': True,
            'primary': primary.get_model_info() if primary is not None else {
                'available': False,
                'error': 'No electricity model available',
            },
        }
        return jsonify(payload), 200
