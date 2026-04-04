"""Auth/session and user/image route registrations extracted from routes.py."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Callable

from flask import jsonify, request, session


def register_auth_user_routes(
    api,
    *,
    csrf,
    require_auth,
    jwt_required,
    create_access_token,
    logger,
    db,
    get_user_model: Callable[[], Any],
    get_image_model: Callable[[], Any],
    coerce_user_id: Callable[[Any], int | None],
    get_user_by_id: Callable[[int], Any],
    get_jwt_user: Callable[[], Any],
    ensure_owner_or_admin: Callable[[Any, int], Any],
    require_admin: Callable[[Any], Any],
    is_admin_user: Callable[[Any], bool],
):
    """Register auth/session and user/image endpoints on the API blueprint."""

    @api.route('/auth/login-json', methods=['POST'])
    @csrf.exempt
    def api_session_login():
        """JSON login helper that sets the Flask session."""
        user_model = get_user_model()
        data = request.get_json(silent=True) or {}
        username_or_email = str(data.get('username') or data.get('email') or '').strip()
        password = data.get('password') or ''

        if not username_or_email or not password:
            return jsonify({'message': 'Username/email and password are required'}), 400

        user = user_model.query.filter(
            (user_model.username == username_or_email) | (user_model.email == username_or_email)
        ).first()

        if not user or not user.check_password(password):
            return jsonify({'message': 'Invalid credentials'}), 401

        if not user.is_active:
            return jsonify({'message': 'Account is deactivated'}), 401

        session['user_id'] = user.id
        logger.info('🔐 JSON login success user_id=%s email=%s', user.id, user.email)

        return jsonify({'message': 'Login successful', 'user': user.to_dict_safe()}), 200

    @api.route('/auth/service-token', methods=['POST'])
    @csrf.exempt
    @require_auth
    def api_issue_service_token():
        """Issue scoped JWT service token for machine-to-machine ingestion clients."""
        actor_id = coerce_user_id(session.get('user_id'))
        actor = get_user_by_id(actor_id) if actor_id is not None else None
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
        user_model = get_user_model()
        actor = get_jwt_user()
        admin_check = require_admin(actor)
        if admin_check is not None:
            return admin_check

        users = user_model.query.all()
        return jsonify([user.to_dict() for user in users])

    @api.route('/users/<int:user_id>', methods=['GET'])
    @jwt_required()
    def get_user(user_id):
        """Get a specific user."""
        user_model = get_user_model()
        actor = get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = user_model.query.get_or_404(user_id)
        return jsonify(user.to_dict())

    @api.route('/users/<int:user_id>', methods=['PUT'])
    @jwt_required()
    def update_user(user_id):
        """Update a user."""
        user_model = get_user_model()
        actor = get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = user_model.query.get_or_404(user_id)
        data = request.get_json(silent=True) or {}

        if 'username' in data:
            existing_user = user_model.query.filter_by(username=data['username']).first()
            if existing_user and existing_user.id != user_id:
                return jsonify({'message': 'Username already exists'}), 400
            user.username = data['username']

        if 'email' in data:
            existing_user = user_model.query.filter_by(email=data['email']).first()
            if existing_user and existing_user.id != user_id:
                return jsonify({'message': 'Email already exists'}), 400
            user.email = data['email']

        if 'is_active' in data:
            if not is_admin_user(actor):
                return jsonify({'message': 'Only admins can change account active status'}), 403
            user.is_active = bool(data['is_active'])

        try:
            db.session.commit()
            return jsonify({'message': 'User updated successfully', 'user': user.to_dict()})
        except Exception:
            db.session.rollback()
            return jsonify({'message': 'Error updating user'}), 500

    @api.route('/users/<int:user_id>', methods=['DELETE'])
    @jwt_required()
    def delete_user(user_id):
        """Delete a user and all associated images."""
        user_model = get_user_model()
        actor = get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user = user_model.query.get_or_404(user_id)

        try:
            db.session.delete(user)
            db.session.commit()
            return jsonify({'message': 'User deleted successfully'})
        except Exception:
            db.session.rollback()
            return jsonify({'message': 'Error deleting user'}), 500

    @api.route('/images', methods=['GET'])
    @jwt_required()
    def get_images():
        """Get images for current user (or all for admins)."""
        image_model = get_image_model()
        actor = get_jwt_user()
        if actor is None:
            return jsonify({'message': 'Authentication required'}), 401

        if is_admin_user(actor):
            images = image_model.query.all()
        else:
            images = image_model.query.filter_by(user_id=actor.id).all()

        return jsonify([image.to_dict() for image in images])

    @api.route('/images', methods=['POST'])
    @jwt_required()
    def create_image():
        """Create a new image."""
        user_model = get_user_model()
        image_model = get_image_model()
        actor = get_jwt_user()
        if actor is None:
            return jsonify({'message': 'Authentication required'}), 401

        data = request.get_json(silent=True) or {}

        if 'title' not in data or 'url' not in data:
            return jsonify({'message': 'Title and URL are required'}), 400

        requested_user_id = coerce_user_id(data.get('user_id'))
        if requested_user_id is None:
            target_user_id = actor.id
        elif requested_user_id == actor.id:
            target_user_id = requested_user_id
        elif is_admin_user(actor):
            target_user_id = requested_user_id
        else:
            return jsonify({'message': 'Forbidden: cannot create images for another user'}), 403

        if not db.session.get(user_model, target_user_id):
            return jsonify({'message': 'User does not exist'}), 400

        new_image = image_model(title=data['title'], url=data['url'], user_id=target_user_id)

        try:
            db.session.add(new_image)
            db.session.commit()
            return jsonify({
                'id': new_image.id,
                'title': new_image.title,
                'url': new_image.url,
                'user_id': new_image.user_id,
                'message': 'Image created successfully',
            }), 201
        except Exception:
            db.session.rollback()
            return jsonify({'message': 'Error creating image'}), 500

    @api.route('/images/<int:image_id>', methods=['DELETE'])
    @jwt_required()
    def delete_image(image_id):
        """Delete an image."""
        image_model = get_image_model()
        actor = get_jwt_user()
        if actor is None:
            return jsonify({'message': 'Authentication required'}), 401

        image = image_model.query.get_or_404(image_id)

        if image.user_id != actor.id and not is_admin_user(actor):
            return jsonify({'message': 'Forbidden: cannot delete another user image'}), 403

        try:
            db.session.delete(image)
            db.session.commit()
            return jsonify({'message': 'Image deleted successfully'})
        except Exception:
            db.session.rollback()
            return jsonify({'message': 'Error deleting image'}), 500

    @api.route('/users/<int:user_id>/images', methods=['GET'])
    @jwt_required()
    def get_user_images(user_id):
        """Get all images for a specific user."""
        user_model = get_user_model()
        image_model = get_image_model()
        actor = get_jwt_user()
        ownership_check = ensure_owner_or_admin(actor, user_id)
        if ownership_check is not None:
            return ownership_check

        user_model.query.get_or_404(user_id)
        images = image_model.query.filter_by(user_id=user_id).all()
        return jsonify([image.to_dict() for image in images])

    @api.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint (public)."""
        return jsonify({'status': 'healthy', 'message': 'Flask API is running'})

    return {
        'api_session_login': api_session_login,
        'api_issue_service_token': api_issue_service_token,
        'get_users': get_users,
        'get_user': get_user,
        'update_user': update_user,
        'delete_user': delete_user,
        'get_images': get_images,
        'create_image': create_image,
        'delete_image': delete_image,
        'get_user_images': get_user_images,
        'health_check': health_check,
    }
