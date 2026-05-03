"""JSON API endpoints for authentication (signup, login, profile, users).

These endpoints mirror the session-based HTML auth routes in
``auth_controller`` but return JSON and authenticate via JWT (Bearer token)
instead of Flask sessions.  All POST endpoints are CSRF-exempt because they
are consumed by non-browser clients (cURL, frontend JS, mobile apps).
"""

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
    """``POST /auth/api/signup`` — register a new user and return a JWT.

    Request JSON body:
        ``username`` (str, ≥3 chars), ``email`` (str, valid format),
        ``password`` (str, ≥6 chars with letter + digit).

    Returns 201 with ``{access_token, user}`` on success.
    Returns 400 for validation failures or duplicate username/email.
    Returns 500 on unexpected DB errors (transaction is rolled back).
    """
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
        new_user.set_password(password)  # bcrypt hash

        db.session.add(new_user)
        db.session.commit()

        logger.info("API signup success user_id=%s email=%s", new_user.id, new_user.email)
        # Issue a JWT immediately so the client can make authenticated calls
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
    """``POST /auth/api/login`` — authenticate and return a JWT.

    Request JSON body:
        ``username`` (str — accepts username or email), ``password`` (str).

    Returns 200 with ``{access_token, user}`` on success.
    Returns 400 if required fields are missing.
    Returns 401 for invalid credentials or deactivated account.
    """
    logger.debug("API login request from %s", request.remote_addr)
    data = request.get_json()

    if not data:
        return jsonify({'message': 'No data provided'}), 400

    username_or_email = data.get('username', '').strip()
    password = data.get('password', '')

    if not username_or_email or not password:
        return jsonify({'message': 'Username/email and password are required'}), 400

    # Lookup by username OR email — same pattern as the session-based login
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
    """``GET /auth/api/profile`` — return the authenticated user's profile (JWT-protected).

    Reads the user ID from the JWT ``sub`` claim and returns the full User
    dict.  Returns 404 if the token references a deleted user.
    """
    current_user_id = int(get_jwt_identity())
    user = db.session.get(User, current_user_id)

    if not user:
        return jsonify({'message': 'User not found'}), 404

    return jsonify({'user': user.to_dict()}), 200


@auth_api_bp.route('/api/users', methods=['GET'])
@jwt_required()
def api_get_all_users():
    """``GET /auth/api/users`` — list all users (JWT-protected, no admin gate).

    Returns 200 with a JSON array of user dicts.  Currently any authenticated
    user can call this; admin gating is enforced on the ``/api/users`` route
    in ``user_controller`` instead.
    """
    users = User.query.all()
    return jsonify([user.to_dict() for user in users]), 200
