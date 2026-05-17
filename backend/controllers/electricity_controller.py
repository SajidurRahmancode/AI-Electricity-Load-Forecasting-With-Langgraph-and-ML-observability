"""Electricity/load forecast route registrations.
Two POST route aliases share one orchestrated forecast implementation and one GET status route.
"""

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, session, request

from backend.infrastructure.auth_guard import require_auth
from backend.helpers.electricity_helpers import get_primary_electricity_model

logger = logging.getLogger(__name__)

electricity_bp = Blueprint('electricity', __name__)


@electricity_bp.route('/forecast/electricity-orchestrated', methods=['POST'])
@electricity_bp.route('/forecast/electricity', methods=['POST'])
@require_auth
def forecast_electricity_load():
    """LangGraph-orchestrated forecast shared by both forecast route aliases."""
    data = request.get_json(silent=True) or {}
    location = data.get('location', 'Tokyo')

    try:
        days = max(1, min(int(data.get('days', 3)), 3))
    except (ValueError, TypeError):
        days = 3

    logger.info(
        'Electricity prediction request user_id=%s location=%s days=%s',
        session.get('user_id'), location, days,
    )
    # Loading the model from the helper function, which uses the path search logic
    em = get_primary_electricity_model()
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
