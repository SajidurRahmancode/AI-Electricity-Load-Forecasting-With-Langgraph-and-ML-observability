# We maintain our core authentication decorators here, keeping session access checks
# consistent and centralized across both our JSON APIs and frontend HTML pages.

import logging
from functools import wraps
from backend.models import db
from backend.models.user import User
from flask import session, jsonify, redirect, url_for

logger = logging.getLogger(__name__)


def require_auth(f):
    # Secures our JSON API endpoints by verifying that the incoming request has a valid active session.

    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' in session:
            return f(*args, **kwargs)

        logger.debug("Unauthenticated request to %s", f.__name__)
        return jsonify({"error": "Authentication required"}), 401

    return decorated


def page_login_required(f):
    # Protects our frontend HTML pages by redirecting unauthenticated visitors directly to the login screen.
    # Additionally, it fetches the current user from the database and passes it to the view function for personalized content rendering.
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


