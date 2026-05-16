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

from flask import session, jsonify, g, redirect, url_for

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


def page_login_required(f):
    """Decorator for HTML page routes.

    Redirects unauthenticated requests to the login page (instead of
    returning a JSON 401).  Clears stale sessions and injects
    ``current_user`` as a keyword argument to the wrapped view.
    """

    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth.login'))
        from backend.models import db, User
        current_user = db.session.get(User, session['user_id'])
        if not current_user:
            session.clear()
            return redirect(url_for('auth.login'))
        return f(*args, current_user=current_user, **kwargs)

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
        }
    return {
        'authenticated': False,
        'actor_type': 'anonymous',
        'actor_id': None,
    }


def get_session_user_id() -> int:
    """Return the current user's id from the session.

    Safe to call only inside a view decorated with :func:`require_auth`.
    """
    return session['user_id']
