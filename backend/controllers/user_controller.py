"""Auth/session and user CRUD route registrations (JWT-protected).

Provides a JSON login endpoint that sets the Flask session, plus full CRUD on
the User model.  All mutating endpoints require JWT authentication; read and
update operations enforce owner-or-admin access, while listing and deletion are
admin-only.
"""

from __future__ import annotations

import logging
from datetime import datetime

from flask import jsonify, request, session
from flask_jwt_extended import jwt_required, get_jwt_identity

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
    """Load User by primary key with a legacy-query fallback for older Flask-SQLAlchemy."""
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
    """Extract the JWT identity and return the corresponding User, or None."""
    user_id = coerce_user_id(get_jwt_identity())
    if user_id is None:
        return None
    return _get_user_by_id(user_id)


def register_auth_user_routes(api):
    """Register auth/session and user CRUD endpoints on the API blueprint.

    Args:
        api: Flask Blueprint (``/api`` prefix) to attach routes to.
    """

    @api.route('/auth/login-json', methods=['POST'])
    @csrf.exempt
    def api_session_login():
        """``POST /api/auth/login-json`` — JSON login that sets the Flask session.

        Unlike ``auth_api_controller.api_login`` (which returns a JWT), this
        endpoint stores ``user_id`` in the server-side session so the caller
        can subsequently use session-authenticated HTML routes.  CSRF-exempt.

        Request JSON: ``{username|email, password}``.
        Returns 200 with ``{user}`` on success, 400/401 on failure.
        """
        data = request.get_json(silent=True) or {}
        username_or_email = str(data.get('username') or data.get('email') or '').strip()
        password = data.get('password') or ''

        if not username_or_email or not password:
            return jsonify({'message': 'Username/email and password are required'}), 400

        # Lookup by username OR email — same dual-field pattern as auth_controller
        user = User.query.filter(
            (User.username == username_or_email) | (User.email == username_or_email)
        ).first()

        if not user or not user.check_password(password):
            return jsonify({'message': 'Invalid credentials'}), 401

        if not user.is_active:
            return jsonify({'message': 'Account is deactivated'}), 401

        # Store in server-side session so subsequent HTML routes see the user
        session['user_id'] = user.id
        logger.info('JSON login success user_id=%s email=%s', user.id, user.email)

        return jsonify({'message': 'Login successful', 'user': user.to_dict_safe()}), 200

    @api.route('/users', methods=['GET'])
    @jwt_required()
    def get_users():
        """``GET /api/users`` — list all users (JWT-protected, admin-only).

        Returns 200 with a JSON array of user dicts.
        Returns 403 if the caller is not an admin (checked via ADMIN_EMAILS).
        """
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
        """``GET /api/users/<id>`` — fetch a single user (JWT, owner-or-admin).

        The caller must be the user themselves or an admin.
        Returns 200 with the user dict, or 403/404.
        """
        actor = _get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = User.query.get_or_404(user_id)
        return jsonify(user.to_dict())

    @api.route('/users/<int:user_id>', methods=['PUT'])
    @jwt_required()
    def update_user(user_id):
        """``PUT /api/users/<id>`` — update user fields (JWT, owner-or-admin).

        Accepts partial JSON body with ``username``, ``email``, and/or
        ``is_active``.  Username/email uniqueness is validated before commit.
        Only admins can toggle ``is_active``; non-admins receive a 403.
        Returns 200 with the updated user dict, or 400/403/404/500.
        """
        logger.info("update_user called for user_id=%s", user_id)
        actor = _get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = User.query.get_or_404(user_id)
        data = request.get_json(silent=True) or {}

        # Validate uniqueness only when the value actually changes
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

        # is_active toggle is admin-only — prevents users from deactivating themselves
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
        """``DELETE /api/users/<id>`` — permanently remove a user (JWT, owner-or-admin).

        Deletes the User row from the database.  On DB error the transaction is
        rolled back and a 500 is returned.  Returns 200 with a success message.
        """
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
        """``GET /api/health`` — lightweight health check (public, no auth).

        Returns 200 ``{status: 'healthy'}`` if the Flask API process is alive.
        """
        return jsonify({'status': 'healthy', 'message': 'Flask API is running'})
