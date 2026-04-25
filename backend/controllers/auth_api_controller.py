"""JSON API endpoints for authentication (signup, login, profile, users)."""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import create_access_token, jwt_required, get_jwt_identity
from backend.models import db, User
from backend.extensions import csrf
from backend.controllers.auth_controller import validate_email, validate_password
import logging

auth_api_bp = Blueprint('auth_api', __name__)
logger = logging.getLogger(__name__)


@auth_api_bp.route('/api/signup', methods=['POST'])
@csrf.exempt
def api_signup():
    """Register a new user (API)"""
    logger.debug("API signup request from %s", request.remote_addr)
    data = request.get_json()

    if not data:
        return jsonify({'message': 'No data provided'}), 400

    username = data.get('username', '').strip()
    email = data.get('email', '').strip()
    password = data.get('password', '')

    if not username or not email or not password:
        return jsonify({'message': 'Username, email, and password are required'}), 400

    if len(username) < 3:
        return jsonify({'message': 'Username must be at least 3 characters long'}), 400

    if not validate_email(email):
        return jsonify({'message': 'Invalid email format'}), 400

    is_valid, password_message = validate_password(password)
    if not is_valid:
        return jsonify({'message': password_message}), 400

    if User.query.filter_by(username=username).first():
        return jsonify({'message': 'Username already exists'}), 400

    if User.query.filter_by(email=email).first():
        return jsonify({'message': 'Email already exists'}), 400

    try:
        new_user = User(username=username, email=email)
        new_user.set_password(password)

        db.session.add(new_user)
        db.session.commit()

        logger.info("API signup success user_id=%s email=%s", new_user.id, new_user.email)
        access_token = create_access_token(identity=str(new_user.id))

        return jsonify({
            'message': 'User created successfully',
            'access_token': access_token,
            'user': new_user.to_dict_safe()
        }), 201

    except Exception as e:
        db.session.rollback()
        logger.error("API signup DB error: %s", e, exc_info=True)
        return jsonify({'message': 'Error creating user'}), 500


@auth_api_bp.route('/api/login', methods=['POST'])
@csrf.exempt
def api_login():
    """Authenticate user and return JWT token (API)"""
    logger.debug("API login request from %s", request.remote_addr)
    data = request.get_json()

    if not data:
        return jsonify({'message': 'No data provided'}), 400

    username_or_email = data.get('username', '').strip()
    password = data.get('password', '')

    if not username_or_email or not password:
        return jsonify({'message': 'Username/email and password are required'}), 400

    user = User.query.filter(
        (User.username == username_or_email) |
        (User.email == username_or_email)
    ).first()

    if not user or not user.check_password(password):
        logger.warning("API login failed identifier=%s ip=%s", username_or_email, request.remote_addr)
        return jsonify({'message': 'Invalid credentials'}), 401

    if not user.is_active:
        logger.warning("API login deactivated account user_id=%s ip=%s", user.id, request.remote_addr)
        return jsonify({'message': 'Account is deactivated'}), 401

    access_token = create_access_token(identity=str(user.id))
    logger.info("API login success user_id=%s ip=%s", user.id, request.remote_addr)

    return jsonify({
        'message': 'Login successful',
        'access_token': access_token,
        'user': user.to_dict_safe()
    }), 200


@auth_api_bp.route('/api/profile', methods=['GET'])
@jwt_required()
def api_get_profile():
    """Get current user profile (API)"""
    current_user_id = int(get_jwt_identity())
    user = db.session.get(User, current_user_id)

    if not user:
        return jsonify({'message': 'User not found'}), 404

    return jsonify({'user': user.to_dict()}), 200


@auth_api_bp.route('/api/users', methods=['GET'])
@jwt_required()
def api_get_all_users():
    """Get all users (admin functionality) (API)"""
    users = User.query.all()
    return jsonify([user.to_dict() for user in users]), 200
