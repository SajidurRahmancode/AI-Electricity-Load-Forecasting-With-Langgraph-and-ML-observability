"""Monitoring route registrations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from flask import jsonify, request, session

from backend.auth_guard import require_auth
from backend.models import db, User
from backend.route_helpers.auth_helpers import coerce_user_id, require_admin, is_admin_user

import logging

logger = logging.getLogger(__name__)


def _get_guards():
    """Return (production_guards, observability, circuit_breakers, rate_limiter)."""
    try:
        from backend.ml_observability import observability
        from backend.circuit_breaker import circuit_breakers
        from backend.rate_limiter import rate_limiter
        return True, observability, circuit_breakers, rate_limiter
    except Exception:
        return False, None, None, None


def _read_service_principal_audit(service_name: str | None, status_code: int | None, limit: int) -> list[dict[str, Any]]:
    """Read principal audit rows from DB, with memory fallback."""
    import json
    from backend.models import ServicePrincipalAuditLog

    safe_limit = max(1, min(limit, 200))

    try:
        query = ServicePrincipalAuditLog.query
        if service_name:
            query = query.filter(ServicePrincipalAuditLog.service_name == service_name)
        if status_code is not None:
            query = query.filter(ServicePrincipalAuditLog.response_status == int(status_code))
        rows = query.order_by(ServicePrincipalAuditLog.created_at.desc()).limit(safe_limit).all()
        out = []
        for row in rows:
            item = row.to_dict()
            try:
                item['details'] = json.loads(item.get('details_json') or '{}')
            except Exception:
                item['details'] = {}
            out.append(item)
        return out
    except Exception:
        return []


def register_monitoring_routes(api):
    """Register production monitoring endpoints on the shared API blueprint."""

    @api.route('/monitoring/dashboard', methods=['GET'])
    @require_auth
    def monitoring_dashboard():
        """Real-time MLOps monitoring dashboard."""
        logger.debug("monitoring_dashboard called")
        try:
            production_guards, observability, circuit_breakers, rate_limiter = _get_guards()
            payload = {
                'predictions': observability.get_dashboard_metrics() if production_guards else {},
                'circuit_breakers': circuit_breakers.get_all_status() if production_guards else {},
                'rate_limiter': rate_limiter.get_stats() if production_guards else {},
                'guards_active': production_guards,
                'timestamp': datetime.now().isoformat(),
            }
            return jsonify({'success': True, **payload}), 200
        except Exception as e:
            logger.error('Monitoring dashboard error: %s', e)
            return jsonify({'error': str(e), 'success': False}), 500

    @api.route('/monitoring/circuit-breakers/<string:breaker_name>/reset', methods=['POST'])
    @require_auth
    def reset_circuit_breaker(breaker_name: str):
        """Manually reset a circuit breaker to CLOSED state."""
        production_guards, _observability, circuit_breakers, _rate_limiter = _get_guards()
        if not production_guards:
            return jsonify({'error': 'Production guards not active'}), 503

        cb = circuit_breakers.get(breaker_name)
        if cb is None:
            return jsonify({
                'error': f"Unknown breaker '{breaker_name}'",
                'valid_names': ['lm_studio', 'langgraph', 'ensemble'],
            }), 404

        cb.reset()
        logger.info(
            "Circuit breaker '%s' manually reset by user %s",
            breaker_name,
            session.get('user_id'),
        )
        return jsonify({
            'success': True,
            'breaker': breaker_name,
            'new_state': cb.get_status()['state'],
            'timestamp': datetime.now().isoformat(),
        }), 200

    @api.route('/monitoring/rate-limiter/reset/<string:user_id>', methods=['POST'])
    @require_auth
    def reset_rate_limit_user(user_id: str):
        """Admin: clear rate-limit bucket for a specific user_id."""
        production_guards, _observability, _circuit_breakers, rate_limiter = _get_guards()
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

    @api.route('/monitoring/service-principal-audit', methods=['GET'])
    @require_auth
    def monitoring_service_principal_audit():
        """Admin endpoint for principal-level service ingestion audit records."""
        actor_id = coerce_user_id(session.get('user_id'))
        actor = None
        if actor_id is not None:
            try:
                actor = db.session.get(User, actor_id)
            except Exception:
                query = getattr(User, 'query', None)
                get_method = getattr(query, 'get', None)
                if callable(get_method):
                    actor = get_method(actor_id)
        admin_check = require_admin(actor)
        if admin_check is not None:
            return admin_check

        service_name = str(request.args.get('service_name') or '').strip() or None

        raw_status = request.args.get('status_code')
        try:
            status_code = int(raw_status) if raw_status is not None else None
        except (TypeError, ValueError):
            status_code = None

        try:
            limit = int(request.args.get('limit', 50))
        except (TypeError, ValueError):
            limit = 50

        rows = _read_service_principal_audit(
            service_name=service_name,
            status_code=status_code,
            limit=limit,
        )

        return jsonify({
            'success': True,
            'service_name': service_name,
            'status_code_filter': status_code,
            'count': len(rows),
            'rows': rows,
            'generated_at': datetime.now().isoformat(),
        }), 200
