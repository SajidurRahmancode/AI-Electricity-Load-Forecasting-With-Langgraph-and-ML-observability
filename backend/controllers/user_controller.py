"""Session login JSON endpoint and health check.
- POST /api/auth/login-json: accepts JSON {username/email, password}, sets Flask session.
- GET /api/health: lightweight health check endpoint."""

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, request, session

from backend.models.user import User

logger = logging.getLogger(__name__)

user_bp = Blueprint('user', __name__)

@user_bp.route('/auth/login-json', methods=['POST'])
def api_session_login():
    """POST /api/auth/login-json — JSON login that sets the Flask session."""
    data = request.get_json(silent=True) or {}
    # Support both 'username' and 'email' fields for login, prioritizing 'username' if both are provided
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


@user_bp.route('/health', methods=['GET'])
def health_check():
    """GET /api/health — lightweight health check."""
    return jsonify({'status': 'healthy', 'message': 'Flask API is running'}), 200
