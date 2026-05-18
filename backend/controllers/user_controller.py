# We handle user session logins and lightweight system health checks here,
# keeping our JSON API responses clean and standardized.

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, request, session

from backend.services.auth_service import AuthService

logger = logging.getLogger(__name__)

user_bp = Blueprint('user', __name__)

@user_bp.route('/auth/login-json', methods=['POST'])
def api_session_login():
    # Authenticates user credentials via JSON and establishes a secure Flask session.
    data = request.get_json(silent=True) or {}
    # Support both 'username' and 'email' fields for login, prioritizing 'username' if both are provided
    username_or_email = str(data.get('username') or data.get('email') or '').strip()
    password = data.get('password') or ''

    success, user, err_msg, err_code = AuthService.authenticate_user(username_or_email, password)

    if not success:
        status_code = 400 if err_code == "missing_fields" else 401
        return jsonify({'message': err_msg or 'Invalid credentials'}), status_code

    if user:
        session['user_id'] = user.id
        logger.info('JSON login success user_id=%s', user.id)
        return jsonify({'message': 'Login successful', 'user': user.to_dict_safe()}), 200

    return jsonify({'message': 'An unexpected error occurred'}), 500


@user_bp.route('/health', methods=['GET'])
def health_check():
    # Verifies that our API is up and running correctly.
    return jsonify({'status': 'healthy', 'message': 'Flask API is running'}), 200
