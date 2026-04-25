"""Shared authentication helpers for API routes.

Primary goals:
- Keep a single, testable implementation of access checks.
- Support both classic session-based auth and JWT-based auth so that
  tools like curl or external clients can authenticate without
  scraping HTML forms.

Typical usage::

    from backend.infrastructure.auth_guard import require_auth, get_session_user_id

    @api.route('/weather/predict', methods=['POST'])
    @require_auth
    def predict():
        user_id = get_session_user_id()
        ...
"""

import logging
from functools import wraps

from flask import session, jsonify, g
from flask_jwt_extended import verify_jwt_in_request, get_jwt_identity, get_jwt

logger = logging.getLogger(__name__)


def _parse_token_scopes(claims: dict) -> set:
    raw_scopes = claims.get('scopes', [])
    if isinstance(raw_scopes, str):
        return {part.strip() for part in raw_scopes.split() if part.strip()}
    if isinstance(raw_scopes, list):
        return {str(part).strip() for part in raw_scopes if str(part).strip()}
    return set()


def _build_actor_from_jwt() -> dict:
    identity = get_jwt_identity()
    claims = get_jwt() if identity is not None else {}

    token_type = str(claims.get('token_type') or 'user').strip().lower()
    if token_type == 'service':
        return {
            'authenticated': True,
            'actor_type': 'service_account',
            'actor_id': None,
            'service_name': str(claims.get('service_name') or identity or 'unknown_service'),
            'scopes': _parse_token_scopes(claims),
            'token_type': token_type,
            'identity': identity,
        }

    return {
        'authenticated': identity is not None,
        'actor_type': 'session_user',
        'actor_id': int(identity) if identity is not None else None,
        'service_name': None,
        'scopes': _parse_token_scopes(claims),
        'token_type': token_type,
        'identity': identity,
    }


def require_auth(f):
    """Decorator that enforces authentication.

    Preferred order:
    1. If a Flask session already has ``user_id`` set, use it.
    2. Otherwise, try to validate a JWT from the request headers
       (``Authorization: Bearer <token>``). On success, mirror the
       identity into the session for downstream helpers.
    3. If neither is present, return a 401 JSON response.
    """

    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' in session:
            return f(*args, **kwargs)

        # Fallback: accept a valid JWT instead of a session cookie.
        try:
            verify_jwt_in_request(optional=True)
            identity = get_jwt_identity()
        except Exception:
            identity = None

        if identity is not None:
            session['user_id'] = identity
            logger.debug(
                "Authenticated via JWT user_id=%s for %s",
                identity,
                f.__name__,
            )
            return f(*args, **kwargs)

        logger.debug("Unauthenticated request to %s", f.__name__)
        return jsonify({"error": "Authentication required"}), 401

    return decorated


def require_auth_or_service(required_scope: str | None = None):
    """Allow either session/JWT user auth or scoped service-account JWT auth."""

    def _decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'user_id' in session:
                g.request_actor = {
                    'authenticated': True,
                    'actor_type': 'session_user',
                    'actor_id': int(session['user_id']),
                    'service_name': None,
                    'scopes': set(),
                    'token_type': 'session',
                    'identity': session['user_id'],
                }
                return f(*args, **kwargs)

            try:
                verify_jwt_in_request(optional=True)
                actor = _build_actor_from_jwt()
            except Exception:
                actor = {'authenticated': False}

            if not actor.get('authenticated'):
                logger.debug("Unauthenticated request to %s", f.__name__)
                return jsonify({"error": "Authentication required"}), 401

            if actor.get('actor_type') == 'service_account' and required_scope:
                if required_scope not in (actor.get('scopes') or set()):
                    logger.warning(
                        "Service scope denied: service=%s required=%s available=%s endpoint=%s",
                        actor.get('service_name'), required_scope, actor.get('scopes'), f.__name__,
                    )
                    return jsonify({
                        "error": "Forbidden: missing required service scope",
                        "required_scope": required_scope,
                    }), 403
                logger.debug("Service auth OK: service=%s scope=%s", actor.get('service_name'), required_scope)

            # For user JWTs, mirror identity into session for existing code paths.
            if actor.get('actor_type') == 'session_user' and actor.get('actor_id') is not None:
                session['user_id'] = actor['actor_id']

            g.request_actor = actor
            return f(*args, **kwargs)

        return decorated

    return _decorator


def get_request_actor() -> dict:
    """Return normalized actor metadata for the current request."""
    actor = getattr(g, 'request_actor', None)
    if isinstance(actor, dict):
        return actor
    if 'user_id' in session:
        return {
            'authenticated': True,
            'actor_type': 'session_user',
            'actor_id': int(session['user_id']),
            'service_name': None,
            'scopes': set(),
            'token_type': 'session',
            'identity': session['user_id'],
        }
    return {
        'authenticated': False,
        'actor_type': 'anonymous',
        'actor_id': None,
        'service_name': None,
        'scopes': set(),
        'token_type': None,
        'identity': None,
    }


def get_session_user_id() -> int:
    """Return the current user's id from the session.

    Safe to call only inside a view decorated with :func:`require_auth`.
    """
    return session['user_id']
