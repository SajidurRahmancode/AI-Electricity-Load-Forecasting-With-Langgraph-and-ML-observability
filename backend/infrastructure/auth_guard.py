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
from flask_jwt_extended import verify_jwt_in_request, get_jwt_identity

logger = logging.getLogger(__name__)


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


def get_request_actor() -> dict:
    """Return normalized actor metadata for the current request.

    Returns:
        Dict with keys: ``authenticated`` (bool), ``actor_type``
        (``"session_user"`` | ``"anonymous"``), ``actor_id`` (int | None),
        ``service_name``, ``scopes`` (set), ``token_type``, ``identity``.
    """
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
