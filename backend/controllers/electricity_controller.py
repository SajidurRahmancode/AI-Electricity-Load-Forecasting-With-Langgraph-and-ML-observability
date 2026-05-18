# We register our electricity load forecasting routes here, connecting incoming API requests
# directly to our LangGraph orchestration engine and model status monitoring endpoints.

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, session, request

from backend.infrastructure.auth_guard import require_auth
from backend.services.electricity_model_service import ElectricityModelService

logger = logging.getLogger(__name__)

electricity_bp = Blueprint('electricity', __name__)


@electricity_bp.route('/forecast/electricity-orchestrated', methods=['POST'])
@electricity_bp.route('/forecast/electricity', methods=['POST'])
@require_auth
def forecast_electricity_load():
    # Triggers our LangGraph-orchestrated electricity load forecasting workflow for the requested location and days.
    data = request.get_json(silent=True) or {}
    location = data.get('location', 'Tokyo')
    # Validate and sanitize 'days' parameter, defaulting to 3 and capping at 3 to prevent excessive load
    try:
        days = max(1, min(int(data.get('days', 3)), 3))
    except (ValueError, TypeError):
        days = 3

    logger.info(
        'Electricity prediction request user_id=%s location=%s days=%s',
        session.get('user_id'), location, days,
    )
    # Instantiate the model service directly
    try:
        em = ElectricityModelService()
    except Exception as exc:
        logger.error('Could not load electricity model service: %s', exc)
        em = None

    if em is None:
        return jsonify({
            'success': False,
            'error': 'Electricity model service is not available.',
        }), 503
    # LangGraph - Orchestrated prediction
    try:
        result = em.predict_for_weather_orchestrated(
            location=location,
            days=days,
            request_data=data,
        )
        return result
    # Error handling for the orchestrated prediction
    except Exception as e:
        logger.error('Electricity load prediction error: %s', e)
        return jsonify({'success': False, 'error': str(e)}), 500


@electricity_bp.route('/electricity/model-status', methods=['GET'])
@require_auth
def electricity_model_status():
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
    return jsonify(payload), 200


@electricity_bp.route('/observability/metrics', methods=['GET'])
@require_auth
def ml_observability_metrics():
    # Returns live MLOps telemetry including rolling latency percentiles, success rates, and method breakdown.
    from backend.infrastructure.ml_observability import observability
    return jsonify(observability.get_dashboard_metrics()), 200

