"""Session login JSON endpoint and health check.

POC version: removed JWT-protected user CRUD (GET/PUT/DELETE /api/users).
Kept: JSON login (sets Flask session), health check.
"""

from __future__ import annotations

import logging

from flask import jsonify, request, session

from backend.extensions import csrf
from backend.models import db, User

logger = logging.getLogger(__name__)


def register_auth_user_routes(api):
    """Register minimal auth endpoints on the API blueprint."""

    @api.route('/auth/login-json', methods=['POST'])
    @csrf.exempt
    def api_session_login():
        """POST /api/auth/login-json — JSON login that sets the Flask session."""
        data = request.get_json(silent=True) or {}
        username_or_email = str(data.get('username') or data.get('email') or '').strip()
        password = data.get('password') or ''

        if not username_or_email or not password:
            return jsonify({'message': 'Username/email and password are required'}), 400

        user = User.query.filter(
            (User.username == username_or_email) | (User.email == username_or_email)
        ).first()

        if not user or not user.check_password(password):
            return jsonify({'message': 'Invalid credentials'}), 401

        if not user.is_active:
            return jsonify({'message': 'Account is deactivated'}), 401

        session['user_id'] = user.id
        logger.info('JSON login success user_id=%s', user.id)
        return jsonify({'message': 'Login successful', 'user': user.to_dict_safe()}), 200

    @api.route('/health', methods=['GET'])
    def health_check():
        """GET /api/health — lightweight health check."""
        return jsonify({'status': 'healthy', 'message': 'Flask API is running'})
