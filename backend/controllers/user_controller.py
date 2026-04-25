"""Auth/session and user route registrations."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from flask import jsonify, request, session
from flask_jwt_extended import jwt_required, get_jwt_identity, create_access_token

from backend.infrastructure.auth_guard import require_auth
from backend.extensions import csrf
from backend.models import db, User
from backend.helpers.auth_helpers import (
    coerce_user_id,
    ensure_owner_or_admin,
    require_admin,
    is_admin_user,
)

logger = logging.getLogger(__name__)


def _get_user_by_id(user_id: int):
    try:
        return db.session.get(User, user_id)
    except Exception as exc:
        logger.debug("db.session.get failed for user_id=%s: %s, trying legacy query", user_id, exc)
        query = getattr(User, 'query', None)
        get_method = getattr(query, 'get', None)
        if callable(get_method):
            try:
                return get_method(user_id)
            except Exception as exc2:
                logger.warning("Legacy query also failed for user_id=%s: %s", user_id, exc2)
                return None
        return None


def _get_jwt_user():
    user_id = coerce_user_id(get_jwt_identity())
    if user_id is None:
        return None
    return _get_user_by_id(user_id)


def register_auth_user_routes(api):
    """Register auth/session and user endpoints on the API blueprint."""

    @api.route('/auth/login-json', methods=['POST'])
    @csrf.exempt
    def api_session_login():
        """JSON login helper that sets the Flask session."""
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
        logger.info('JSON login success user_id=%s email=%s', user.id, user.email)

        return jsonify({'message': 'Login successful', 'user': user.to_dict_safe()}), 200

    @api.route('/auth/service-token', methods=['POST'])
    @csrf.exempt
    @require_auth
    def api_issue_service_token():
        """Issue scoped JWT service token for machine-to-machine ingestion clients."""
        actor_id = coerce_user_id(session.get('user_id'))
        actor = _get_user_by_id(actor_id) if actor_id is not None else None
        admin_check = require_admin(actor)
        if admin_check is not None:
            return admin_check

        data = request.get_json(silent=True) or {}
        service_name = str(data.get('service_name') or '').strip()
        if not service_name:
            return jsonify({'error': 'service_name is required'}), 400

        raw_scopes = data.get('scopes', ['actual-load:ingest'])
        if isinstance(raw_scopes, str):
            scopes = [s.strip() for s in raw_scopes.split() if s.strip()]
        elif isinstance(raw_scopes, list):
            scopes = [str(s).strip() for s in raw_scopes if str(s).strip()]
        else:
            scopes = []

        if not scopes:
            return jsonify({'error': 'At least one scope is required'}), 400

        try:
            expires_minutes = int(data.get('expires_minutes', 30))
        except (TypeError, ValueError):
            expires_minutes = 30
        expires_minutes = max(5, min(expires_minutes, 24 * 60))

        token = create_access_token(
            identity=f'service:{service_name}',
            expires_delta=timedelta(minutes=expires_minutes),
            additional_claims={
                'token_type': 'service',
                'service_name': service_name,
                'scopes': scopes,
                'issued_by_user_id': actor.id if actor else None,
            },
        )

        return jsonify({
            'success': True,
            'service_name': service_name,
            'scopes': scopes,
            'expires_minutes': expires_minutes,
            'access_token': token,
        }), 200

    @api.route('/users', methods=['GET'])
    @jwt_required()
    def get_users():
        """Get all users (protected route)."""
        logger.debug("get_users called")
        actor = _get_jwt_user()
        admin_check = require_admin(actor)
        if admin_check is not None:
            return admin_check

        users = User.query.all()
        return jsonify([user.to_dict() for user in users])

    @api.route('/users/<int:user_id>', methods=['GET'])
    @jwt_required()
    def get_user(user_id):
        """Get a specific user."""
        actor = _get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = User.query.get_or_404(user_id)
        return jsonify(user.to_dict())

    @api.route('/users/<int:user_id>', methods=['PUT'])
    @jwt_required()
    def update_user(user_id):
        """Update a user."""
        logger.info("update_user called for user_id=%s", user_id)
        actor = _get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = User.query.get_or_404(user_id)
        data = request.get_json(silent=True) or {}

        if 'username' in data:
            existing_user = User.query.filter_by(username=data['username']).first()
            if existing_user and existing_user.id != user_id:
                return jsonify({'message': 'Username already exists'}), 400
            user.username = data['username']

        if 'email' in data:
            existing_user = User.query.filter_by(email=data['email']).first()
            if existing_user and existing_user.id != user_id:
                return jsonify({'message': 'Email already exists'}), 400
            user.email = data['email']

        if 'is_active' in data:
            if not is_admin_user(actor):
                return jsonify({'message': 'Only admins can change account active status'}), 403
            user.is_active = bool(data['is_active'])

        try:
            db.session.commit()
            logger.info("User updated successfully: user_id=%s", user_id)
            return jsonify({'message': 'User updated successfully', 'user': user.to_dict()})
        except Exception as exc:
            db.session.rollback()
            logger.error("Error updating user_id=%s: %s", user_id, exc, exc_info=True)
            return jsonify({'message': 'Error updating user'}), 500

    @api.route('/users/<int:user_id>', methods=['DELETE'])
    @jwt_required()
    def delete_user(user_id):
        """Delete a user and all associated images."""
        logger.info("delete_user called for user_id=%s", user_id)
        actor = _get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = User.query.get_or_404(user_id)

        try:
            db.session.delete(user)
            db.session.commit()
            logger.info("User deleted: user_id=%s", user_id)
            return jsonify({'message': 'User deleted successfully'})
        except Exception as exc:
            db.session.rollback()
            logger.error("Error deleting user_id=%s: %s", user_id, exc, exc_info=True)
            return jsonify({'message': 'Error deleting user'}), 500

    @api.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint (public)."""
        return jsonify({'status': 'healthy', 'message': 'Flask API is running'})
