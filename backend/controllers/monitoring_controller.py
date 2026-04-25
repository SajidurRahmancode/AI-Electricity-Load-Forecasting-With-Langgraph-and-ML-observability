"""Monitoring route registrations."""

from __future__ import annotations

from datetime import datetime

from flask import jsonify, session

from backend.infrastructure.auth_guard import require_auth

import logging

from backend.helpers.utils import get_production_guards as _get_guards_dict

logger = logging.getLogger(__name__)


def _get_guards():
    """Return (production_guards, observability, rate_limiter)."""
    g = _get_guards_dict()
    return g['active'], g['observability'], g['rate_limiter']


def register_monitoring_routes(api):
    """Register production monitoring endpoints on the shared API blueprint."""

    @api.route('/monitoring/dashboard', methods=['GET'])
    @require_auth
    def monitoring_dashboard():
        """Real-time MLOps monitoring dashboard."""
        logger.debug("monitoring_dashboard called")
        try:
            production_guards, observability, rate_limiter = _get_guards()
            payload = {
                'predictions': observability.get_dashboard_metrics() if production_guards else {},
                'rate_limiter': rate_limiter.get_stats() if production_guards else {},
                'guards_active': production_guards,
                'timestamp': datetime.now().isoformat(),
            }
            return jsonify({'success': True, **payload}), 200
        except Exception as e:
            logger.error('Monitoring dashboard error: %s', e)
            return jsonify({'error': str(e), 'success': False}), 500

    @api.route('/monitoring/rate-limiter/reset/<string:user_id>', methods=['POST'])
    @require_auth
    def reset_rate_limit_user(user_id: str):
        """Admin: clear rate-limit bucket for a specific user_id."""
        production_guards, _observability, rate_limiter = _get_guards()
        if not production_guards:
            return jsonify({'error': 'Production guards not active'}), 503

        rate_limiter.reset_user(user_id)
        logger.info(
            "Rate limit reset for user '%s' by admin %s",
            user_id,
            session.get('user_id'),
        )
        return jsonify({
            'success': True,
            'cleared_user': user_id,
            'timestamp': datetime.now().isoformat(),
        }), 200

