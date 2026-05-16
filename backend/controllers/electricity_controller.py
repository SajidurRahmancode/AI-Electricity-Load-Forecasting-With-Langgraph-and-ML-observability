"""Electricity/load forecast route registrations.
Two POST route aliases share one orchestrated forecast implementation and one GET status route.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict

from flask import jsonify, session, request

from backend.infrastructure.auth_guard import require_auth
from backend.scripts.synthetic_weather import generate_daily_series

logger = logging.getLogger(__name__)

# Default weather fallback values (used when synthetic data is also absent)
_WEATHER_DEFAULTS: Dict[str, float] = {
    'forecast_temp':     20.0,
    'forecast_humidity': 65.0,
    'forecast_solar':     4.5,
    'forecast_wind':      6.0,
    'forecast_rain':      4.8,
    'forecast_cloud':     3.3,
}


def register_electricity_routes(
    api,
    *,
    get_primary_electricity_model: Callable[[], Any],
    persist_forecast_ledger_entry: Callable[..., Dict[str, Any] | None],
):
    """Register electricity forecast routes on the API blueprint."""

    def _predict_electricity_load():
        """Core prediction handler for electricity forecast endpoints."""

        data = request.get_json(silent=True) or {}
        location = 'Tokyo'

        raw_days = data.get('days')
        if raw_days is not None:
            requested_days = int(raw_days)
        else:
            raw_horizon = data.get('horizon_hours')
            if raw_horizon is None:
                requested_days = 3
            else:
                horizon_hours = int(raw_horizon)
                requested_days = max(1, (horizon_hours + 23) // 24)

        days = max(1, min(requested_days, 3))

        logger.info(
            'Electricity prediction request user_id=%s location=%s days=%s',
            session.get('user_id'), location, days,
        )

        em = get_primary_electricity_model()
        if em is None:
            return jsonify({
                'success': False,
                'error': 'Electricity model service is not available.',
            }), 503

        daily_weather = generate_daily_series(days=days)
        day0 = daily_weather[0] if daily_weather else {}

        # Build weather features: user override → synthetic → hardcoded default
        weather_features = {
            k: float(data[k]) if data.get(k) is not None else float(day0.get(k, v))
            for k, v in _WEATHER_DEFAULTS.items()
        }

        try:
            # Load observability service if available (optional — fails silently)
            obs_service = None
            try:
                from backend.infrastructure.ml_observability import observability as obs_service
            except Exception:
                pass

            common_kwargs = {
                'location': location,
                'days': days,
                **weather_features,
                'season': data.get('season'),
                'is_holiday': int(data.get('is_holiday', 0)),
                'belnder_forecast': float(data.get('belnder_forecast', 1076.5)),
                'daily_features': daily_weather,
            }

            # LangGraph is a hard dependency; fail fast if missing
            result = em.predict_for_weather_orchestrated(
                **common_kwargs,
                observability_service=obs_service,
            )
            return result

        except Exception as e:
            logger.error('Electricity load prediction error: %s', e)
            return jsonify({'success': False, 'error': str(e)}), 500

    # --- Routes ---

    @api.route('/forecast/electricity-orchestrated', methods=['POST'])
    @api.route('/forecast/electricity', methods=['POST'])
    @require_auth
    def forecast_electricity_load():
        """LangGraph-orchestrated forecast shared by both forecast route aliases."""
        return _predict_electricity_load()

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