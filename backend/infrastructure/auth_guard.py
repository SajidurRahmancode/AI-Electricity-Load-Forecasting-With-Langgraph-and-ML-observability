"""Shared authentication helpers for API routes.
- Keep a single, testable implementation of access checks.
- Enforce classic session-based auth consistently across API routes.
"""

import logging
from functools import wraps
from backend.models import db
from backend.models.user import User
from flask import session, jsonify, redirect, url_for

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
        
        current_user = db.session.get(User, session['user_id'])
        if not current_user:
            session.clear()
            return redirect(url_for('auth.login'))
        return f(*args, current_user=current_user, **kwargs)

    return decorated


