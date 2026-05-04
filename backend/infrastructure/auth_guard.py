"""Shared authentication helpers for API routes.

Primary goals:
- Keep a single, testable implementation of access checks.
- Enforce classic session-based auth consistently across API routes.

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

logger = logging.getLogger(__name__)


def require_auth(f):
    """Decorator that enforces authentication.

    Requires a Flask session containing ``user_id``.
    If absent, returns a 401 JSON response.
    """

    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' in session:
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
