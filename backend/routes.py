from flask import Blueprint, request, jsonify, render_template, session
from flask_jwt_extended import jwt_required, get_jwt_identity, create_access_token
from backend.models import (
    db,
    User,
    Image,
    ForecastHealthSnapshot,
    LoadForecast,
    LoadForecastAudit,
    ForecastActualLoadLink,
    ServiceReplayNonceGuard,
    ServicePrincipalAuditLog,
)
from backend.extensions import csrf
import json
import hashlib
import logging
import os
from datetime import datetime, timedelta
import threading
import time
from functools import wraps
from typing import Optional, Any, Dict, List
from sqlalchemy import func

from backend.auth_guard import (
    require_auth,
    require_auth_or_service,
    get_session_user_id,
    get_request_actor,
)

try:
    from backend.websocket_service import websocket_service
except Exception:
    websocket_service = None

# ---------------------------------------------------------------------------
# Production AI/ML infrastructure
# ---------------------------------------------------------------------------
try:
    from backend.rate_limiter   import rate_limiter
    from backend.circuit_breaker import circuit_breakers
    from backend.prompt_security import security_guard
    from backend.ml_observability import observability
    try:
        from backend.validators import WeatherPredictionRequest, ValidationError, PYDANTIC_AVAILABLE
    except Exception:
        PYDANTIC_AVAILABLE = False
        WeatherPredictionRequest = None
        ValidationError = Exception
    PRODUCTION_GUARDS = True
except Exception as _prod_err:
    PRODUCTION_GUARDS = False
    logger_boot = logging.getLogger(__name__)
    logger_boot.warning("Production guards not loaded: %s", _prod_err)
    rate_limiter = None
    circuit_breakers = None
    security_guard = None
    observability = None
    WeatherPredictionRequest = None
    ValidationError = Exception
    PYDANTIC_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_SERVICE_REPLAY_LOCK = threading.Lock()
_SERVICE_REPLAY_CACHE: Dict[str, float] = {}
_SERVICE_AUDIT_FALLBACK: List[Dict[str, Any]] = []

api = Blueprint('api', __name__)


def _coerce_user_id(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _get_jwt_user() -> Optional[User]:
    user_id = _coerce_user_id(get_jwt_identity())
    if user_id is None:
        return None
    return db.session.get(User, user_id)


def _admin_email_set() -> set:
    raw_value = os.getenv('ADMIN_EMAILS', '')
    return {
        email.strip().lower()
        for email in raw_value.split(',')
        if email.strip()
    }


def _is_admin_user(user: Optional[User]) -> bool:
    if user is None:
        return False
    admins = _admin_email_set()
    if not admins:
        return False
    return user.email.lower() in admins


def _ensure_owner_or_admin(actor: Optional[User], target_user_id: int):
    if actor is None:
        return jsonify({'message': 'Authentication required'}), 401
    if actor.id == target_user_id or _is_admin_user(actor):
        return None
    return jsonify({'message': 'Forbidden: insufficient privileges'}), 403


def _require_admin(actor: Optional[User]):
    if actor is None:
        return jsonify({'message': 'Authentication required'}), 401
    if _is_admin_user(actor):
        return None
    return jsonify({'message': 'Forbidden: admin privileges required'}), 403


@api.route('/auth/login-json', methods=['POST'])
@csrf.exempt
def api_session_login():
    """JSON login helper that sets the Flask session.

    This endpoint is designed for tools like curl where handling
    HTML forms and CSRF tokens is inconvenient. It accepts a JSON
    body with ``username`` (or ``email``) and ``password``, verifies
    the user, and stores ``user_id`` in the Flask session so that
    ``@require_auth``-protected routes can be called using the
    resulting session cookie.

    Request JSON::

        {"username": "username1@gmail.com", "password": "username1@gmail.com"}

    """

    data = request.get_json(silent=True) or {}
    username_or_email = str(
        data.get('username') or data.get('email') or ''
    ).strip()
    password = data.get('password') or ''

    if not username_or_email or not password:
        return jsonify({
            'message': 'Username/email and password are required'
        }), 400

    user = User.query.filter(
        (User.username == username_or_email) |
        (User.email == username_or_email)
    ).first()

    if not user or not user.check_password(password):
        return jsonify({'message': 'Invalid credentials'}), 401

    if not user.is_active:
        return jsonify({'message': 'Account is deactivated'}), 401

    session['user_id'] = user.id
    logger.info("🔐 JSON login success user_id=%s email=%s", user.id, user.email)

    return jsonify({
        'message': 'Login successful',
        'user': user.to_dict_safe(),
    }), 200


@api.route('/auth/service-token', methods=['POST'])
@csrf.exempt
@require_auth
def api_issue_service_token():
    """Issue scoped JWT service token for machine-to-machine ingestion clients."""
    actor_id = _coerce_user_id(session.get('user_id'))
    actor = db.session.get(User, actor_id) if actor_id is not None else None
    admin_check = _require_admin(actor)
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
        identity=f"service:{service_name}",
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

# Initialize weather service and WebSocket integration
# Initialize weather service lazily to prevent boot hangs
_weather_service_instance = None

def get_weather_service():
    """Lazily initialize and return the weather service instance"""
    global _weather_service_instance
    if _weather_service_instance is None:
        try:
            from backend.weather_service import LoadForecastService
            from backend.websocket_service import websocket_service as ws_service
            
            logger.info("🔄 Creating LoadForecastService instance...")
            _weather_service_instance = LoadForecastService()
            
            # Initialize weather service with WebSocket support if LangGraph is available
            if hasattr(_weather_service_instance, 'langgraph_service') and _weather_service_instance.langgraph_service:
                _weather_service_instance.langgraph_service.websocket_service = ws_service
                logger.info("✅ LangGraph service connected to WebSocket")
            
            logger.info("✅ Weather prediction service initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize weather service: {e}")
            return None
    return _weather_service_instance

@api.route('/users', methods=['GET'])
@jwt_required()
def get_users():
    """Get all users (protected route)"""
    actor = _get_jwt_user()
    admin_check = _require_admin(actor)
    if admin_check is not None:
        return admin_check

    users = User.query.all()
    return jsonify([user.to_dict() for user in users])

@api.route('/users/<int:user_id>', methods=['GET'])
@jwt_required()
def get_user(user_id):
    """Get a specific user"""
    actor = _get_jwt_user()
    ownership_check = _ensure_owner_or_admin(actor, user_id)
    if ownership_check is not None:
        return ownership_check

    user = User.query.get_or_404(user_id)
    return jsonify(user.to_dict())

@api.route('/users/<int:user_id>', methods=['PUT'])
@jwt_required()
def update_user(user_id):
    """Update a user"""
    actor = _get_jwt_user()
    ownership_check = _ensure_owner_or_admin(actor, user_id)
    if ownership_check is not None:
        return ownership_check

    user = User.query.get_or_404(user_id)
    data = request.get_json(silent=True) or {}
    
    if 'username' in data:
        # Check if username is already taken by another user
        existing_user = User.query.filter_by(username=data['username']).first()
        if existing_user and existing_user.id != user_id:
            return jsonify({'message': 'Username already exists'}), 400
        user.username = data['username']
    
    if 'email' in data:
        # Check if email is already taken by another user
        existing_user = User.query.filter_by(email=data['email']).first()
        if existing_user and existing_user.id != user_id:
            return jsonify({'message': 'Email already exists'}), 400
        user.email = data['email']
    
    if 'is_active' in data:
        if not _is_admin_user(actor):
            return jsonify({'message': 'Only admins can change account active status'}), 403
        user.is_active = bool(data['is_active'])
    
    try:
        db.session.commit()
        return jsonify({
            'message': 'User updated successfully',
            'user': user.to_dict()
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({'message': 'Error updating user'}), 500

@api.route('/users/<int:user_id>', methods=['DELETE'])
@jwt_required()
def delete_user(user_id):
    """Delete a user and all associated images"""
    actor = _get_jwt_user()
    ownership_check = _ensure_owner_or_admin(actor, user_id)
    if ownership_check is not None:
        return ownership_check

    user = User.query.get_or_404(user_id)
    
    try:
        # Associated images will be deleted automatically due to cascade
        db.session.delete(user)
        db.session.commit()
        return jsonify({'message': 'User deleted successfully'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'message': 'Error deleting user'}), 500

@api.route('/images', methods=['GET'])
@jwt_required()
def get_images():
    """Get all images (protected route)"""
    actor = _get_jwt_user()
    if actor is None:
        return jsonify({'message': 'Authentication required'}), 401

    if _is_admin_user(actor):
        images = Image.query.all()
    else:
        images = Image.query.filter_by(user_id=actor.id).all()

    return jsonify([image.to_dict() for image in images])

@api.route('/images', methods=['POST'])
@jwt_required()
def create_image():
    """Create a new image"""
    actor = _get_jwt_user()
    if actor is None:
        return jsonify({'message': 'Authentication required'}), 401

    data = request.get_json(silent=True) or {}

    if 'title' not in data or 'url' not in data:
        return jsonify({'message': 'Title and URL are required'}), 400

    requested_user_id = _coerce_user_id(data.get('user_id'))
    if requested_user_id is None:
        target_user_id = actor.id
    elif requested_user_id == actor.id:
        target_user_id = requested_user_id
    elif _is_admin_user(actor):
        target_user_id = requested_user_id
    else:
        return jsonify({'message': 'Forbidden: cannot create images for another user'}), 403

    if not db.session.get(User, target_user_id):
        return jsonify({'message': 'User does not exist'}), 400
    
    new_image = Image(
        title=data['title'],
        url=data['url'],
        user_id=target_user_id
    )
    
    try:
        db.session.add(new_image)
        db.session.commit()
        return jsonify({
            'id': new_image.id,
            'title': new_image.title,
            'url': new_image.url,
            'user_id': new_image.user_id,
            'message': 'Image created successfully'
        }), 201
    except Exception as e:
        db.session.rollback()
        return jsonify({'message': 'Error creating image'}), 500

@api.route('/images/<int:image_id>', methods=['DELETE'])
@jwt_required()
def delete_image(image_id):
    """Delete an image"""
    actor = _get_jwt_user()
    if actor is None:
        return jsonify({'message': 'Authentication required'}), 401

    image = Image.query.get_or_404(image_id)

    if image.user_id != actor.id and not _is_admin_user(actor):
        return jsonify({'message': 'Forbidden: cannot delete another user image'}), 403
    
    try:
        db.session.delete(image)
        db.session.commit()
        return jsonify({'message': 'Image deleted successfully'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'message': 'Error deleting image'}), 500

@api.route('/users/<int:user_id>/images', methods=['GET'])
@jwt_required()
def get_user_images(user_id):
    """Get all images for a specific user"""
    actor = _get_jwt_user()
    ownership_check = _ensure_owner_or_admin(actor, user_id)
    if ownership_check is not None:
        return ownership_check

    user = User.query.get_or_404(user_id)
    images = Image.query.filter_by(user_id=user_id).all()
    return jsonify([image.to_dict() for image in images])

@api.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint (public)"""
    return jsonify({'status': 'healthy', 'message': 'Flask API is running'})

@api.route('/weather/test', methods=['GET', 'POST'])
def test_weather_api():
    """Test endpoint to verify API connectivity"""
    try:
        logger.info("🧪 Weather API test endpoint called")
        
        # Check session authentication
        from flask import session
        if 'user_id' not in session:
            logger.warning("❌ Unauthorized test request")
            return jsonify({'error': 'Authentication required', 'endpoint': 'test'}), 401
        
        # Check if service is available
        ws = get_weather_service()
        service_status = "available" if ws is not None else "unavailable"
        
        # Get request info
        method = request.method
        data = None
        
        if method == 'POST':
            if request.is_json:
                data = request.get_json()
                logger.info(f"📊 Received JSON: {data}")
            else:
                data = request.form.to_dict()
                logger.info(f"📊 Received form: {data}")
        else:
            data = request.args.to_dict()
            logger.info(f"📊 Received query: {data}")
        
        logger.info("✅ Weather API test completed successfully")
        
        return jsonify({
            'status': 'success',
            'message': 'Weather API endpoint is working',
            'method': method,
            'data_received': data,
            'weather_service': service_status,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"❌ Weather API test failed: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API test failed: {str(e)}',
            'endpoint': 'test'
        }), 500

@api.route('/weather/test', methods=['GET'])
def test_weather_service():
    """Test weather service functionality"""
    from flask import session
    if 'user_id' not in session:
        return jsonify({'error': 'Authentication required'}), 401
    
    ws = get_weather_service()
    if ws is None:
        return jsonify({
            'error': 'Weather service not available',
            'status': 'failed'
        })
    
    try:
        # Test basic functionality
        summary = ws.get_data_summary()
        recent_data = ws.get_recent_weather_data(3)
        
        return jsonify({
            'status': 'success',
            'message': 'Weather service is working',
            'data_available': summary is not None,
            'recent_data_available': recent_data is not None,
            'records_count': len(ws.data) if ws.data is not None else 0
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Weather service test failed: {str(e)}'
        }), 500

@api.route('/weather/predict', methods=['GET', 'POST'])
@csrf.exempt
@require_auth
def predict_weather():
    """Weather prediction endpoint using LangChain and Gemini AI"""
    try:
        logger.info("🔮 Weather prediction request received")
        
        ws = get_weather_service()
        if ws is None:
            logger.error("❌ Weather service not available")
            return jsonify({
                'error': 'Weather service not available',
                'message': 'Please check Gemini API key configuration'
            }), 500
        
        # Get parameters from request
        if request.method == 'POST':
            if request.is_json:
                data = request.get_json() or {}
                logger.info(f"📊 Received JSON data: {data}")
            else:
                data = request.form.to_dict()
                logger.info(f"📊 Received form data: {data}")
        else:
            data = request.args.to_dict()
            logger.info(f"📊 Received query params: {data}")
        
        location = data.get('location', 'Tokyo')
        prediction_days = int(data.get('prediction_days', 3))
        
        logger.info(f"🌍 Predicting weather for {location}, {prediction_days} days")
        
        # Validate input
        if prediction_days < 1 or prediction_days > 10:
            logger.warning(f"❌ Invalid prediction days: {prediction_days}")
            return jsonify({
                'error': 'Invalid prediction days',
                'message': 'Prediction days must be between 1 and 10'
            }), 400
        
        # Generate prediction
        logger.info("🤖 Calling weather service for prediction...")
        result = ws.predict_weather(location, prediction_days)
        
        logger.info(f"📈 Prediction result status: {result.get('success', False)}")
        
        if result.get('success'):
            logger.info("✅ Weather prediction completed successfully")
            return jsonify(result), 200
        else:
            logger.error(f"❌ Weather prediction failed: {result.get('error', 'Unknown error')}")
            return jsonify(result), 500
            
    except ValueError as e:
        logger.error(f"❌ ValueError in predict_weather: {e}")
        return jsonify({
            'error': 'Invalid input data',
            'message': str(e),
            'success': False
        }), 400
    except Exception as e:
        logger.error(f"❌ Exception in predict_weather: {e}")
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e),
            'success': False
        }), 500

@api.route('/weather/data-summary', methods=['GET'])
def get_weather_data_summary():
    """Get summary of the weather dataset"""
    # Check session-based authentication
    from flask import session
    if 'user_id' not in session:
        return jsonify({'error': 'Authentication required'}), 401
    
    ws = get_weather_service()
    if ws is None:
        return jsonify({
            'error': 'Weather service not available'
        }), 500
    
    try:
        print("Getting weather data summary...")  # Debug log
        summary = ws.get_data_summary()
        print(f"Summary result: {summary}")  # Debug log
        
        if summary:
            return jsonify(summary)
        else:
            return jsonify({
                'error': 'Unable to load data summary'
            }), 500
    except Exception as e:
        print(f"Exception in get_weather_data_summary: {e}")
        return jsonify({
            'error': 'Failed to get data summary',
            'message': str(e)
        }), 500

@api.route('/weather/recent-data', methods=['GET'])
def get_recent_weather_data():
    """Get recent weather data for visualization"""
    # Check session-based authentication
    from flask import session
    if 'user_id' not in session:
        return jsonify({'error': 'Authentication required'}), 401
    
    ws = get_weather_service()
    if ws is None:
        return jsonify({
            'error': 'Weather service not available'
        }), 500
    
    try:
        days = int(request.args.get('days', 7))
        recent_data = ws.get_recent_weather_data(days)
        
        if recent_data is not None:
            # Convert to JSON-serializable format
            result = {
                'data': recent_data.to_dict('records'),
                'dates': [str(date) for date in recent_data.index],
                'days_requested': days
            }
            return jsonify(result)
        else:
            return jsonify({
                'error': 'Unable to load recent data'
            }), 500
    except Exception as e:
        return jsonify({
            'error': 'Failed to get recent data',
            'message': str(e)
        }), 500

# ===================== RAG-ENHANCED WEATHER ENDPOINTS =====================

@api.route('/weather/predict-rag', methods=['POST'])
@csrf.exempt
@require_auth
def predict_weather_rag():
    """Enhanced weather prediction using RAG + historical patterns"""
    try:
        logger.info("🧠 RAG-enhanced weather prediction request received")

        ws = get_weather_service()
        if not ws:
            return jsonify({'error': 'Weather service not available'}), 500
        
        # Get request data
        data = request.get_json() if request.is_json else {}
        location = data.get('location', 'Tokyo')
        timeframe = int(data.get('timeframe', 7))
        
        # Validate timeframe
        if timeframe < 1 or timeframe > 14:
            return jsonify({'error': 'Timeframe must be between 1 and 14 days'}), 400
        
        logger.info(f"🔍 Starting RAG prediction: {location}, {timeframe} days")
        
        # Generate RAG-enhanced prediction
        prediction = ws.predict_weather_with_rag(location, timeframe)
        
        return jsonify({
            'prediction': prediction,
            'location': location,
            'timeframe': timeframe,
            'method': 'RAG-Enhanced',
            'timestamp': datetime.now().isoformat(),
            'success': True
        }), 200
        
    except Exception as e:
        logger.error(f"❌ RAG prediction error: {str(e)}")
        return jsonify({'error': f'RAG prediction failed: {str(e)}'}), 500

@api.route('/weather/rag-search', methods=['POST'])
@csrf.exempt
def rag_search_patterns():
    """Search historical weather patterns using RAG"""
    try:
        logger.info("🔍 RAG weather pattern search request received")
        
        # Check authentication
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401
        
        ws = get_weather_service()
        if not ws or not ws.rag_service:
            return jsonify({'error': 'RAG service not available'}), 500
        
        # Get request data
        data = request.get_json() if request.is_json else {}
        query = data.get('query', '')
        limit = int(data.get('limit', 5))
        
        if not query:
            return jsonify({'error': 'Query parameter required'}), 400
        
        if limit > 20:
            limit = 20  # Cap results
        
        logger.info(f"🔍 RAG searching patterns: '{query}', limit: {limit}")
        
        # Search using RAG service
        results = ws.rag_service.retrieve_similar_weather(query, k=limit)
        
        # Format results
        formatted_results = []
        for result in results:
            formatted_results.append({
                'content': result.get('content', ''),
                'metadata': result.get('metadata', {}),
                'doc_type': result.get('doc_type', 'unknown'),
                'relevance_score': result.get('relevance_score', 0.0)
            })
        
        return jsonify({
            'success': True,
            'query': query,
            'results': formatted_results,
            'count': len(formatted_results),
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"❌ RAG search error: {str(e)}")
        return jsonify({'error': f'RAG search failed: {str(e)}'}), 500

@api.route('/weather/rag-stats', methods=['GET'])
def get_rag_stats():
    """Get RAG service statistics and status"""
    try:
        logger.info("📊 RAG statistics request received")
        
        # Check authentication
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401
        
        ws = get_weather_service()
        if not ws:
            return jsonify({'error': 'Weather service not available'}), 500
        
        # Get RAG service stats
        if ws.rag_service:
            rag_stats = ws.rag_service.get_stats()
            rag_available = ws.rag_service.is_available()
            
            return jsonify({
                'success': True,
                'rag_available': rag_available,
                'stats': rag_stats,
                'service_status': 'active' if rag_available else 'inactive',
                'timestamp': datetime.now().isoformat()
            }), 200
        else:
            return jsonify({
                'success': False,
                'rag_available': False,
                'stats': {},
                'service_status': 'not_initialized',
                'error': 'RAG service not initialized',
                'timestamp': datetime.now().isoformat()
            }), 200
        
    except Exception as e:
        logger.error(f"❌ RAG stats error: {str(e)}")
        return jsonify({'error': f'RAG stats failed: {str(e)}'}), 500

# ===== LOCAL LLM ENDPOINTS =====

@api.route('/weather/predict-local', methods=['POST'])
@csrf.exempt  # Exempt from CSRF for API
@require_auth
def predict_weather_local():
    """Local LLM weather prediction endpoint"""
    try:
        logger.info("🏠 Local LLM weather prediction request received")
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        logger.info(f"📊 Received JSON data: {data}")
        
        location = data.get('location', 'Tokyo')
        timeframe = int(data.get('timeframe', 3))
        
        # Validate inputs
        if timeframe < 1 or timeframe > 10:
            return jsonify({"error": "Timeframe must be between 1 and 10 days"}), 400
            
        logger.info(f"🏠 Predicting weather for {location}, {timeframe} days using local LLM")
        logger.info("🤖 Calling weather service for local LLM prediction...")
        
        # Get local LLM prediction
        ws = get_weather_service()
        if not ws:
             return jsonify({"error": "Weather service not available"}), 500
        result = ws.predict_weather_with_local_llm(location, timeframe)
        
        if result and result.get('success'):
            logger.info("✅ Local LLM weather prediction successful")
            return jsonify(result), 200
        else:
            logger.error(f"❌ Local LLM weather prediction failed: {result}")
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"❌ Local LLM prediction endpoint error: {str(e)}")
        return jsonify({
            "error": f"Server error: {str(e)}",
            "success": False
        }), 500

@api.route('/weather/predict-rag-local', methods=['POST'])
@csrf.exempt  # Exempt from CSRF for API
@require_auth
def predict_weather_rag_local():
    """RAG + Local LLM weather prediction endpoint"""
    try:
        logger.info("🧠 RAG + Local LLM weather prediction request received")
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        location = data.get('location', 'Tokyo')
        timeframe = int(data.get('timeframe', 7))
        
        # Validate inputs
        if timeframe < 1 or timeframe > 10:
            return jsonify({"error": "Timeframe must be between 1 and 10 days"}), 400
            
        logger.info(f"🧠 Predicting weather for {location}, {timeframe} days using RAG + Local LLM")
        
        # Get RAG + Local LLM prediction
        ws = get_weather_service()
        if not ws:
             return jsonify({"error": "Weather service not available"}), 500
        result = ws.predict_weather_with_rag_local_llm(location, timeframe)
        
        if result and result.get('success'):
            logger.info("✅ RAG + Local LLM weather prediction successful")
            return jsonify(result), 200
        else:
            logger.error(f"❌ RAG + Local LLM prediction failed")
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"❌ RAG + Local LLM prediction endpoint error: {str(e)}")
        return jsonify({
            "error": f"Server error: {str(e)}",
            "success": False
        }), 500

@api.route('/weather/predict-hybrid', methods=['POST'])
@csrf.exempt  # Exempt from CSRF for API
@require_auth
def predict_weather_hybrid():
    """Hybrid prediction endpoint with intelligent fallback"""
    try:
        logger.info("🔄 Hybrid weather prediction request received")
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        location = data.get('location', 'Tokyo')
        timeframe = int(data.get('timeframe', 3))
        prefer_local = data.get('prefer_local', True)
        
        # Validate inputs
        if timeframe < 1 or timeframe > 10:
            return jsonify({"error": "Timeframe must be between 1 and 10 days"}), 400
            
        logger.info(f"🔄 Hybrid prediction for {location}, {timeframe} days (prefer_local={prefer_local})")
        
        # Get hybrid prediction
        ws = get_weather_service()
        if not ws:
             return jsonify({"error": "Weather service not available"}), 500
        result = ws.predict_weather_hybrid(location, timeframe, prefer_local)
        
        if result and result.get('success'):
            logger.info("✅ Hybrid weather prediction successful")
            return jsonify(result), 200
        else:
            logger.error(f"❌ Hybrid prediction failed")
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"❌ Hybrid prediction endpoint error: {str(e)}")
        return jsonify({
            "error": f"Server error: {str(e)}",
            "success": False
        }), 500

@api.route('/weather/lm-studio-status', methods=['GET'])
def get_lm_studio_status():
    """Get LM Studio service status and connection info"""
    try:
        if 'user_id' not in session:
            return jsonify({"error": "Authentication required"}), 401
            
        logger.info("📊 LM Studio status request received")
        
        # Get LM Studio status
        ws = get_weather_service()
        if not ws:
             return jsonify({"error": "Weather service not available"}), 500
        status = ws.get_lm_studio_status()
        
        return jsonify({
            'success': True,
            'lm_studio_status': status,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"❌ LM Studio status error: {str(e)}")
        return jsonify({
            'error': f'LM Studio status check failed: {str(e)}',
            'success': False
        }), 500

@api.route('/weather/predict-multiquery-rag', methods=['POST'])
@csrf.exempt  # Exempt from CSRF for API
@require_auth
def predict_weather_multiquery_rag():
    """Weather prediction using enhanced Multi-Query RAG with AI-powered query generation"""
    try:
        logger.info("🔍 Multi-Query RAG weather prediction request received")
        
        # Check if services are available
        ws = get_weather_service()
        if ws is None:
            logger.error("❌ Weather service not initialized")
            return jsonify({
                "error": "Weather service not available",
                "success": False
            }), 500

        # Get request data
        data = request.get_json(silent=True) or {}
        if not data:
            return jsonify({"error": "No data provided"}), 400

        location = data.get('location', 'Tokyo')
        try:
            days = int(data.get('days', data.get('timeframe', 3)))
        except (TypeError, ValueError):
            return jsonify({"error": "Days/timeframe must be an integer"}), 400
        season = data.get('season', None)
        try:
            k = int(data.get('k', 10))
        except (TypeError, ValueError):
            k = 10

        # Validate inputs
        if days < 1 or days > 14:
            return jsonify({"error": "Days must be between 1 and 14"}), 400

        if k < 5 or k > 20:
            k = 10  # Default to 10
        
        if not ws.rag_service or not ws.rag_service.is_available():
            logger.warning("⚠️ RAG service not available - falling back to hybrid prediction")
            fallback_result = ws.predict_weather_hybrid(
                location=location,
                prediction_days=days,
                prefer_local=True
            )
            if fallback_result and fallback_result.get('success'):
                fallback_result['method'] = 'multi-query-rag-fallback-hybrid'
                fallback_result['fallback_reason'] = 'rag_service_unavailable'
                ledger_entry = _persist_forecast_ledger_entry(
                    result=fallback_result,
                    request_data=data,
                    default_location=location,
                    default_method='multiquery_rag_fallback',
                )
                if ledger_entry:
                    fallback_result.update(ledger_entry)
                return jsonify(fallback_result), 200

            return jsonify({
                "error": "RAG service not available",
                "success": False
            }), 503
        
        logger.info(f"🔍 Multi-Query RAG for {location}, {days} days, season={season}, k={k}")
        
        # Get LM Studio service for AI query generation
        lm_studio = ws.lm_studio_service if ws.lm_studio_service and ws.lm_studio_service.available else None
        
        if lm_studio:
            logger.info(f"✅ Using LM Studio ({lm_studio.model_name}) for AI query generation")
        else:
            logger.info("⚠️ LM Studio not available - using template-based query generation")
        
        # Perform multi-query retrieval
        rag_result = ws.rag_service.multi_query_retrieval(
            location=location,
            days=days,
            season=season,
            k=k,
            lm_studio_service=lm_studio
        )
        
        # Check if we got results
        if not rag_result['documents']:
            logger.warning("⚠️ No documents retrieved from multi-query RAG")
            return jsonify({
                "error": "No relevant historical data found",
                "query_variations": rag_result['query_variations'],
                "success": False
            }), 404
        
        # Generate prediction using LM Studio if available
        prediction_text = ""
        method_used = "template-based"
        
        if lm_studio:
            try:
                # Build context from top documents
                context = "\n\n".join([
                    f"Document {i+1}:\n{doc['content']}" 
                    for i, doc in enumerate(rag_result['documents'][:5])
                ])
                
                # Create prediction prompt
                prompt = f"""Based on historical weather data for {location}, predict the weather for the next {days} days.

Historical Context from Multiple Retrieval Queries:
{context}

Season: {season or 'current season'}

Provide a detailed {days}-day forecast including:
1. Overall weather pattern and trends
2. Temperature range (high/low)
3. Precipitation probability
4. Humidity levels
5. Wind conditions
6. Any notable weather patterns or warnings

Format your response as a clear, day-by-day forecast."""

                logger.info(f"🤖 Generating prediction with {lm_studio.model_name}")
                prediction_response = lm_studio.generate_chat(
                    messages=[
                        {"role": "system", "content": "You are an expert meteorologist providing accurate, detailed weather forecasts based on historical patterns."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=1500,
                    temperature=0.3
                )
                
                if prediction_response:
                    prediction_text = prediction_response
                    method_used = f"ai-powered ({lm_studio.model_name})"
                    logger.info(f"✅ AI prediction generated: {len(prediction_text)} characters")
                else:
                    logger.warning("⚠️ AI prediction returned empty")
                    prediction_text = "AI prediction unavailable - see retrieved context below"
                    method_used = "context-only"
                    
            except Exception as e:
                logger.error(f"❌ AI prediction generation failed: {e}")
                prediction_text = f"AI prediction error: {str(e)}"
                method_used = "error-fallback"
        else:
            # No LM Studio - provide summary of retrieved context
            prediction_text = f"Retrieved {len(rag_result['documents'])} relevant historical weather patterns for {location}. See context below for details."
            method_used = "context-only"
        
        # Build response
        response = {
            'success': True,
            'location': location,
            'days': days,
            'season': season,
            'prediction': prediction_text,
            'rag_stats': {
                'query_variations': rag_result['query_variations'],
                'total_retrieved': rag_result['total_retrieved'],
                'final_count': rag_result['final_count'],
                'deduplication_removed': rag_result.get('deduplication', 0),
                'ai_query_generation': lm_studio is not None,
                'model_used': lm_studio.model_name if lm_studio else None
            },
            'context_samples': [
                {
                    'content': doc['content'][:200] + '...' if len(doc['content']) > 200 else doc['content'],
                    'doc_type': doc.get('doc_type', 'unknown'),
                    'source_query': doc.get('source_query', 'N/A')[:60] + '...' if doc.get('source_query', '') else 'N/A'
                }
                for doc in rag_result['documents'][:3]
            ],
            'method': f'multi-query-rag-{method_used}',
            'timestamp': datetime.now().isoformat()
        }

        ledger_entry = _persist_forecast_ledger_entry(
            result=response,
            request_data=data,
            default_location=location,
            default_method=response.get('method') or 'multiquery_rag_forecast',
        )
        if ledger_entry:
            response.update(ledger_entry)
        
        logger.info(f"✅ Multi-Query RAG prediction successful: {method_used}")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"❌ Multi-Query RAG prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Multi-Query RAG prediction failed: {str(e)}',
            'success': False
        }), 500

@api.route('/weather/predict-langchain-rag', methods=['POST'])
@csrf.exempt  # Exempt from CSRF for API
@require_auth
def predict_weather_langchain_rag():
    """Ultimate weather prediction using LangChain + RAG orchestration"""
    try:
        logger.info("🧠 LangChain + RAG weather prediction request received")
        
        # Check if weather service is available
        ws = get_weather_service()
        if ws is None:
            logger.error("❌ Weather service not initialized")
            return jsonify({
                "error": "Weather service not available. Please check server configuration.",
                "suggestion": "The service requires proper API keys. Try using local-only methods.",
                "alternatives": [
                    "Local LLM Only (if LM Studio is running)",
                    "Statistical Analysis (always available)"
                ],
                "success": False
            }), 503
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        location = data.get('location', 'Tokyo')
        timeframe = int(data.get('timeframe', 3))
        
        # Validate inputs
        if timeframe < 1 or timeframe > 10:
            return jsonify({"error": "Timeframe must be between 1 and 10 days"}), 400
            
        logger.info(f"🧠 LangChain + RAG prediction for {location}, {timeframe} days")
        
        # Check if the method exists on the weather service
        ws = get_weather_service()
        if not ws or not hasattr(ws, 'predict_weather_langchain_rag'):
            logger.error("❌ LangChain + RAG method not available on weather service")
            return jsonify({
                "error": "LangChain + RAG method not available",
                "suggestion": "Service may not be fully initialized. Try another prediction method.",
                "alternatives": [
                    "🏠 Local LLM Only",
                    "🧠 RAG + Local LLM", 
                    "🔄 Hybrid Smart Fallback"
                ],
                "success": False
            }), 503
        
        # Get LangChain + RAG prediction
        result = ws.predict_weather_langchain_rag(location, timeframe)
        
        if result and result.get('success'):
            logger.info("✅ LangChain + RAG weather prediction successful")
            return jsonify(result), 200
        else:
            logger.error(f"❌ LangChain + RAG prediction failed")
            
            # Determine error type for better frontend handling
            error_response = result or {"error": "Prediction failed", "success": False}
            
            # Check for timeout conditions
            if result and (
                result.get('timeout_occurred') or
                (result.get('error') and 'timeout' in str(result.get('error')).lower()) or
                (result.get('note') and 'taking longer than expected' in str(result.get('note')).lower())
            ):
                error_response['error_type'] = 'timeout'
                if not error_response.get('error'):
                    error_response['error'] = 'Prediction is taking longer than expected'
            
            # Check for service unavailable conditions
            elif result and (
                'not available' in str(result.get('error', '')).lower() or
                'service unavailable' in str(result.get('error', '')).lower() or
                'not properly initialized' in str(result.get('error', '')).lower()
            ):
                error_response['error_type'] = 'service_unavailable'
                if not error_response.get('error'):
                    error_response['error'] = 'AI service is not currently available'
            
            return jsonify(error_response), 500
            
    except Exception as e:
        logger.error(f"❌ LangChain + RAG prediction endpoint error: {str(e)}")
        return jsonify({
            "error": f"Server error: {str(e)}",
            "success": False
        }), 500

@api.route('/weather/langchain-rag-status', methods=['GET'])
def get_langchain_rag_status():
    """Get LangChain + RAG service status and capabilities"""
    try:
        if 'user_id' not in session:
            return jsonify({"error": "Authentication required"}), 401
            
        logger.info("📊 LangChain + RAG status request received")
        
        # Get LangChain + RAG status
        ws = get_weather_service()
        if not ws:
             return jsonify({"error": "Weather service not available"}), 500
        status = ws.get_langchain_rag_status()
        
        return jsonify({
            'success': True,
            'langchain_rag_status': status,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"❌ LangChain + RAG status error: {str(e)}")
        return jsonify({
            'error': f'LangChain + RAG status check failed: {str(e)}',
            'success': False
        }), 500

@api.route('/weather/service-overview', methods=['GET'])
def get_service_overview():
    """Get comprehensive overview of all weather prediction services"""
    try:
        if 'user_id' not in session:
            return jsonify({"error": "Authentication required"}), 401
            
        logger.info("📈 Service overview request received")
        
        overview = {
            'timestamp': datetime.now().isoformat(),
            'services': {}
        }
        
        # Check Gemini service
        ws = get_weather_service()
        overview['services']['gemini'] = {
            'name': 'Google Gemini AI',
            'available': ws is not None and hasattr(ws, 'llm') and ws.llm is not None,
            'type': 'cloud',
            'quota_limited': True,
            'endpoints': ['/weather/predict']
        }
        
        # Check RAG service
        rag_available = ws is not None and ws.rag_service is not None
        overview['services']['rag'] = {
            'name': 'RAG (Retrieval Augmented Generation)',
            'available': rag_available,
            'type': 'enhancement',
            'quota_limited': True,  # Because it uses Gemini embeddings
            'endpoints': ['/weather/predict-rag', '/weather/rag-search']
        }
        
        # Check LM Studio service
        lm_studio_available = (
            ws is not None and 
            hasattr(ws, 'lm_studio') and 
            ws.lm_studio is not None and 
            ws.lm_studio.available
        )
        overview['services']['lm_studio'] = {
            'name': 'LM Studio Local LLM',
            'available': lm_studio_available,
            'type': 'local',
            'quota_limited': False,
            'endpoints': ['/weather/predict-local', '/weather/predict-rag-local']
        }
        
        # Check hybrid service
        overview['services']['hybrid'] = {
            'name': 'Hybrid Intelligent Fallback',
            'available': True,  # Always available with statistical fallback
            'type': 'intelligent',
            'quota_limited': False,
            'endpoints': ['/weather/predict-hybrid'],
            'fallback_chain': ['RAG + Local LLM', 'Local LLM', 'RAG + Gemini', 'Standard Gemini', 'Statistical Analysis']
        }
        
        # Check statistical fallback
        overview['services']['statistical'] = {
            'name': 'Statistical Analysis',
            'available': True,
            'type': 'fallback',
            'quota_limited': False,
            'endpoints': ['Embedded in all prediction methods']
        }
        
        # Summary
        available_services = sum(1 for service in overview['services'].values() if service['available'])
        quota_free_services = sum(1 for service in overview['services'].values() if service['available'] and not service['quota_limited'])
        
        overview['summary'] = {
            'total_services': len(overview['services']),
            'available_services': available_services,
            'quota_free_services': quota_free_services,
            'recommended_endpoint': '/weather/predict-hybrid',
            'status': '✅ Operational' if available_services >= 2 else '⚠️ Limited'
        }
        
        return jsonify({
            'success': True,
            'overview': overview
        }), 200
        
    except Exception as e:
        logger.error(f"❌ Service overview error: {str(e)}")
        return jsonify({
            'error': f'Service overview failed: {str(e)}',
            'success': False
        }), 500

@api.route('/weather/predict-langgraph', methods=['POST'])
@require_auth
def predict_weather_langgraph():
    """Ultimate weather prediction using LangGraph multi-agent system"""
    try:
        logger.info("🧠 LangGraph multi-agent weather prediction request received")
        
        # Get request data
        data = request.get_json()
        if not data:
            return jsonify({
                "error": "No JSON data provided",
                "success": False
            }), 400
        
        location = data.get('location', 'Tokyo')
        timeframe = data.get('timeframe', 3)
        
        # Validate inputs
        if not isinstance(timeframe, int) or timeframe < 1 or timeframe > 14:
            return jsonify({
                "error": "Invalid timeframe. Must be between 1 and 14 days",
                "success": False
            }), 400
        
        logger.info(f"🧠 LangGraph multi-agent prediction for {location}, {timeframe} days")
        
        # Check if LangGraph method is available
        ws = get_weather_service()
        if not ws or not hasattr(ws, 'predict_weather_with_langgraph'):
            logger.error("❌ LangGraph multi-agent method not available on weather service")
            return jsonify({
                "error": "LangGraph multi-agent method not available",
                "success": False,
                "alternatives": [
                    "🧠 LangChain + RAG: /weather/predict-langchain-rag",
                    "🏠 Local LLM: /weather/predict-local",
                    "📚 RAG + Local LLM: /weather/predict-rag-local"
                ]
            }), 503
        
        # Directly call the LangGraph-aware prediction method.
        # The WeatherPredictionService already implements its own
        # intelligent fallbacks (LangChain + RAG, local LLM, statistical)
        # and internal timeouts where appropriate.
        result = ws.predict_weather_with_langgraph(location, timeframe)
        
        if result and result.get('success'):
            logger.info("✅ LangGraph multi-agent weather prediction successful")
            # --- Parse the LLM's prediction string server-side so the frontend
            #     always receives a clean structured array, even when the raw
            #     string is truncated or wrapped in ```json fences. ---
            raw_pred = result.get('prediction', '')
            if isinstance(raw_pred, str):
                import re as _re
                stripped = _re.sub(r'^```json\s*', '', raw_pred.strip(), flags=_re.IGNORECASE)
                stripped = _re.sub(r'^```\s*', '', stripped, flags=_re.IGNORECASE)
                stripped = _re.sub(r'```\s*$', '', stripped, flags=_re.IGNORECASE).strip()
                parsed_forecast = None

                # Strategy 1: direct parse (works when JSON is complete)
                try:
                    parsed_forecast = json.loads(stripped)
                except json.JSONDecodeError:
                    pass

                # Strategy 2: extract every complete {…} day-object via regex.
                # Robust regardless of where truncation occurs — no bracket-counting needed.
                if not (parsed_forecast and isinstance(parsed_forecast.get('predictions'), list)):
                    day_matches = _re.findall(r'\{[^{}]+\}', stripped)
                    complete_days = []
                    for m in day_matches:
                        try:
                            obj = json.loads(m)
                            # Accept objects that look like a forecast day
                            if 'day' in obj or 'conditions' in obj or 'temperature_c' in obj:
                                complete_days.append(obj)
                        except Exception:
                            pass
                    if complete_days:
                        # Salvage analysis text if present
                        analysis_match = _re.search(
                            r'"analysis"\s*:\s*"(.*?)(?:"|$)', stripped, _re.DOTALL)
                        analysis_text = analysis_match.group(1) if analysis_match else ''
                        parsed_forecast = {'predictions': complete_days, 'analysis': analysis_text}
                        logger.info(f"✅ Forecast repaired via day-object extraction: {len(complete_days)} days")

                if parsed_forecast and isinstance(parsed_forecast.get('predictions'), list):
                    result['forecast_days']     = parsed_forecast['predictions']
                    result['forecast_analysis'] = parsed_forecast.get('analysis', '')
                    logger.info(f"✅ Forecast parsed server-side: {len(result['forecast_days'])} days")

            ledger_entry = _persist_forecast_ledger_entry(
                result=result,
                request_data=data,
                default_location=location,
                default_method='langgraph_forecast',
            )
            if ledger_entry:
                result.update(ledger_entry)
            return jsonify(result), 200
        else:
            logger.error(f"❌ LangGraph multi-agent prediction failed")
            
            # Determine error type for better frontend handling
            error_response = result or {"error": "Prediction failed", "success": False}
            
            # Check for timeout conditions
            if result and (
                result.get('timeout_occurred') or
                (result.get('error') and 'timeout' in str(result.get('error')).lower()) or
                (result.get('note') and 'taking longer than expected' in str(result.get('note')).lower())
            ):
                error_response['error_type'] = 'timeout'
                if not error_response.get('error'):
                    error_response['error'] = 'Prediction is taking longer than expected'
            
            # Check for service unavailable conditions
            elif result and (
                'not available' in str(result.get('error', '')).lower() or
                'service unavailable' in str(result.get('error', '')).lower() or
                'not properly initialized' in str(result.get('error', '')).lower()
            ):
                error_response['error_type'] = 'service_unavailable'
                if not error_response.get('error'):
                    error_response['error'] = 'LangGraph multi-agent service is not currently available'
            
            return jsonify(error_response), 500
            
    except Exception as e:
        logger.error(f"❌ LangGraph multi-agent prediction endpoint error: {str(e)}")
        return jsonify({
            "error": f"Server error: {str(e)}",
            "success": False
        }), 500

@api.route('/weather/predict-langgraph-websocket', methods=['POST'])
def predict_weather_langgraph_websocket():
    """Ultimate weather prediction using LangGraph multi-agent system with real-time WebSocket updates"""
    try:
        if 'user_id' not in session:
            return jsonify({"error": "Authentication required"}), 401
        
        logger.info("🧠🔗 LangGraph WebSocket multi-agent weather prediction request received")
        
        # Get request data
        data = request.get_json()
        if not data:
            return jsonify({
                "error": "No JSON data provided",
                "success": False
            }), 400
        
        location = data.get('location', 'Tokyo')
        timeframe = data.get('timeframe', 3)
        
        # Validate inputs
        if not isinstance(timeframe, int) or timeframe < 1 or timeframe > 14:
            return jsonify({
                "error": "Timeframe must be an integer between 1 and 14 days",
                "success": False
            }), 400
            
        if not location or len(location.strip()) == 0:
            return jsonify({
                "error": "Location cannot be empty",
                "success": False
            }), 400
        
        logger.info(f"🧠🔗 LangGraph WebSocket prediction for {location}, {timeframe} days")
        
        # Check if weather service supports LangGraph
        ws = get_weather_service()
        if not ws:
            return jsonify({
                "error": "Weather service not available",
                "success": False,
                "error_type": "service_unavailable"
            }), 503
        
        if not hasattr(ws, 'predict_weather_with_langgraph'):
            return jsonify({
                "error": "LangGraph multi-agent system not available in weather service",
                "success": False,
                "error_type": "feature_unavailable",
                "available_methods": ["basic", "rag", "local_llm"] 
            }), 501
        
        # Start WebSocket workflow if available
        workflow_id = None
        if websocket_service:
            workflow_id = websocket_service.start_workflow(
                workflow_type='weather_prediction',
                params={'location': location, 'prediction_days': timeframe}
            )
            logger.info(f"🔗 Started WebSocket workflow: {workflow_id}")
        
        # Get LangGraph multi-agent prediction with WebSocket support
        result = ws.predict_weather_with_langgraph(
            location=location, 
            prediction_days=timeframe,
            workflow_id=workflow_id
        )
        
        if result and result.get('success'):
            logger.info("✅ LangGraph WebSocket multi-agent weather prediction successful")
            
            # Add WebSocket workflow ID to response
            if workflow_id:
                result['workflow_id'] = workflow_id
                result['websocket_enabled'] = True
            
            return jsonify(result), 200
        else:
            logger.error(f"❌ LangGraph WebSocket multi-agent prediction failed")
            error_response = {
                "error": result.get('error', 'LangGraph prediction failed - unknown error'),
                "success": False,
                "method": "langgraph_websocket_failed",
                "location": location,
                "timeframe": timeframe,
                "error_type": "prediction_failed"
            }
            
            # Broadcast error if WebSocket is available
            if websocket_service and workflow_id:
                websocket_service.broadcast_error(workflow_id, error_response['error'])
            
            return jsonify(error_response), 500
            
    except Exception as e:
        logger.error(f"❌ LangGraph WebSocket prediction endpoint error: {str(e)}")
        
        # Broadcast error if WebSocket is available
        if 'workflow_id' in locals() and websocket_service and workflow_id:
            websocket_service.broadcast_error(workflow_id, f"Server error: {str(e)}")
        
        return jsonify({
            "error": f"Server error: {str(e)}",
            "success": False,
            "error_type": "server_error"
        }), 500

@api.route('/weather/langgraph-status', methods=['GET'])
def get_langgraph_status():
    """Get LangGraph multi-agent service status and capabilities"""
    try:
        if 'user_id' not in session:
            return jsonify({"error": "Authentication required"}), 401
            
        logger.info("📊 LangGraph multi-agent status request received")
        
        # Get LangGraph status
        ws = get_weather_service()
        if not ws:
             return jsonify({"error": "Weather service not available"}), 500
        status = ws.get_langgraph_status() or {}

        # Flatten key fields so frontend status widgets can read them
        # directly (backwards-compatible: keep full status under
        # "langgraph_status" as well).
        available = bool(status.get('available'))
        agent_configs = status.get('agent_configs') or {}

        return jsonify({
            'success': True,
            'langgraph_status': status,
            'langgraph_available': available,
            'agent_configs': agent_configs,
            'agent_count': len(agent_configs),
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"❌ LangGraph status check error: {str(e)}")
        return jsonify({
            'error': f'LangGraph status check failed: {str(e)}',
            'success': False
        }), 500


# ---------------------------------------------------------------------------
# Week 4: Ensemble prediction endpoint
# ---------------------------------------------------------------------------

@api.route('/weather/predict-ensemble', methods=['POST'])
@require_auth
def predict_weather_ensemble():
    """
    Confidence-weighted ensemble prediction with full production guards.

    Combines LangGraph, Multi-query RAG, Standard RAG, and Statistical
    predictions via Qwen3 CoT meta-synthesis.

    Body JSON fields:
      location         str   default "Tokyo"
      days             int   1-14, default 3
      season           str   "auto"|"Winter"|"Spring"|"Summer"|"Autumn"
      enable_multiquery bool  default true
    """
    try:
        user_id = str(get_session_user_id())

        # --- Rate limiting ---
        if PRODUCTION_GUARDS:
            allowed, rl_info = rate_limiter.check(user_id, 'authenticated')
            if not allowed:
                return jsonify({"error": "Rate limit exceeded", **rl_info}), 429

        data = request.get_json() or {}

        # --- Input schema validation (Pydantic) ---
        if PRODUCTION_GUARDS and PYDANTIC_AVAILABLE and WeatherPredictionRequest:
            try:
                req = WeatherPredictionRequest(**data)
                location         = req.location
                days             = req.days
                season           = req.season or 'auto'
                enable_multiquery = req.enable_multiquery
            except ValidationError as ve:
                if PRODUCTION_GUARDS: rate_limiter.release(user_id)
                return jsonify({"error": "Validation failed", "details": str(ve)}), 400
        else:
            location          = str(data.get('location', 'Tokyo')).strip() or 'Tokyo'
            days              = int(data.get('days', data.get('prediction_days', 3)))
            season            = str(data.get('season', 'auto'))
            enable_multiquery = bool(data.get('enable_multiquery', True))

        # --- Prompt injection guard ---
        if PRODUCTION_GUARDS:
            sec = security_guard.validate_location(location)
            if not sec.is_safe:
                rate_limiter.release(user_id)
                return jsonify({"error": sec.rejection_reason, "success": False}), 400
            location = sec.sanitized_input

        # --- Basic validation ---
        if not (1 <= days <= 14):
            if PRODUCTION_GUARDS: rate_limiter.release(user_id)
            return jsonify({"error": "days must be between 1 and 14"}), 400
        if season not in ('auto', 'Winter', 'Spring', 'Summer', 'Autumn'):
            season = 'auto'

        logger.info(
            "🎯 Ensemble prediction: location=%s days=%d season=%s multiquery=%s",
            location, days, season, enable_multiquery
        )

        ws = get_weather_service()
        if not ws:
            return jsonify({"error": "Weather service not available", "success": False}), 503

        import concurrent.futures as _cf
        _ens_timeout = 300
        _pool2 = _cf.ThreadPoolExecutor(max_workers=1)
        _future2 = _pool2.submit(
            ws.predict_weather_ensemble,
            location=location,
            prediction_days=days,
            season=season,
            enable_multiquery=enable_multiquery,
        )
        _pool2.shutdown(wait=False)  # Don't block on cleanup
        try:
            result = _future2.result(timeout=_ens_timeout)
        except _cf.TimeoutError:
            logger.warning(f"⏱️ Ensemble route timeout after {_ens_timeout}s")
            if PRODUCTION_GUARDS: rate_limiter.release(user_id)
            return jsonify({
                "success": False,
                "error": "Ensemble prediction timed out. The model took too long to respond.",
                "error_type": "timeout",
                "location": location,
                "days": days
            }), 504

        if result and result.get('success'):
            ledger_entry = _persist_forecast_ledger_entry(
                result=result,
                request_data=data,
                default_location=location,
                default_method='ensemble_forecast',
            )
            if ledger_entry:
                result.update(ledger_entry)
            logger.info("✅ Ensemble prediction successful")
            return jsonify(result), 200
        else:
            logger.error("❌ Ensemble prediction failed: %s", result.get('error', 'unknown'))
            return jsonify({
                "error": result.get('error', 'Ensemble prediction failed'),
                "success": False,
                "method": "ensemble_failed",
                "location": location,
                "prediction_days": days,
            }), 500

    except (TypeError, ValueError) as e:
        if PRODUCTION_GUARDS: rate_limiter.release(str(get_session_user_id()) if 'user_id' in session else '__none__')
        return jsonify({"error": f"Invalid parameters: {str(e)}", "success": False}), 400

    except Exception as e:
        logger.error("❌ Ensemble endpoint error: %s", str(e))
        if PRODUCTION_GUARDS: rate_limiter.release(str(get_session_user_id()) if 'user_id' in session else '__none__')
        return jsonify({"error": f"Server error: {str(e)}", "success": False}), 500

    finally:
        if PRODUCTION_GUARDS:
            try:
                rate_limiter.release(str(session.get('user_id', '__none__')))
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Forecast aliases (/api/forecast/*)
# These endpoints provide load/forecast-focused naming while reusing the
# existing weather-centric handlers for backwards compatibility.
# ---------------------------------------------------------------------------

@api.route('/forecast/predict-ensemble', methods=['POST'])
@csrf.exempt
@require_auth
def forecast_predict_ensemble():
    """Alias for the ensemble prediction endpoint under /api/forecast.

    Internally delegates to /weather/predict-ensemble so existing
    orchestration remains unchanged while clients can begin using a
    load-forecast-oriented URL.
    """

    return predict_weather_ensemble()


@api.route('/forecast/predict-langgraph', methods=['POST'])
@csrf.exempt
@require_auth
def forecast_predict_langgraph():
    """Alias for the LangGraph multi-agent endpoint under /api/forecast."""

    return predict_weather_langgraph()


@api.route('/forecast/predict-multiquery-rag', methods=['POST'])
@csrf.exempt
@require_auth
def forecast_predict_multiquery_rag():
    """Alias for the multi-query RAG endpoint under /api/forecast."""

    return predict_weather_multiquery_rag()


@api.route('/forecast/electricity', methods=['POST'])
@csrf.exempt
@require_auth
def forecast_electricity_load():
    """Alias for the primary electricity load prediction endpoint.

    Delegates to /weather/predict-electricity so that the electricity
    model can be accessed via a forecast-centric URL.
    """

    return predict_electricity_load()


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_iso_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        # Support UTC suffix while keeping local naive behavior used by existing code.
        return datetime.fromisoformat(text.replace('Z', '+00:00')).replace(tzinfo=None)
    except ValueError:
        return None


def _parse_service_request_timestamp(raw_value: Any) -> Optional[datetime]:
    """Parse service timestamp from epoch-seconds or ISO-8601 header values."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None

    try:
        # Accept whole-second unix timestamps.
        if text.isdigit():
            return datetime.utcfromtimestamp(int(text))
        as_float = float(text)
        if as_float > 1_000_000_000:
            return datetime.utcfromtimestamp(as_float)
    except (TypeError, ValueError, OverflowError):
        pass

    return _as_iso_datetime(text)


def _service_replay_window_seconds() -> int:
    try:
        value = int(os.getenv('SERVICE_REPLAY_WINDOW_SECONDS', '300'))
    except (TypeError, ValueError):
        value = 300
    return max(30, min(value, 3600))


def _cleanup_service_replay_cache(now_epoch: float) -> None:
    expired = [key for key, expiry in _SERVICE_REPLAY_CACHE.items() if expiry <= now_epoch]
    for key in expired:
        _SERVICE_REPLAY_CACHE.pop(key, None)


def _validate_service_replay_guard(actor: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate timestamp+nonce and enforce dedupe for service ingestion requests."""
    if (actor or {}).get('actor_type') != 'service_account':
        return {'success': True, 'mode': 'not_service'}

    service_name = str(actor.get('service_name') or '').strip() or 'unknown_service'
    nonce = str(request.headers.get('X-Service-Nonce') or '').strip()
    ts_raw = request.headers.get('X-Service-Timestamp')
    request_ts = _parse_service_request_timestamp(ts_raw)

    if not nonce:
        return {
            'success': False,
            'status_code': 400,
            'error': 'Missing X-Service-Nonce header',
            'service_name': service_name,
            'nonce': nonce,
        }
    if len(nonce) < 8 or len(nonce) > 128:
        return {
            'success': False,
            'status_code': 400,
            'error': 'X-Service-Nonce must be between 8 and 128 characters',
            'service_name': service_name,
            'nonce': nonce,
        }
    if request_ts is None:
        return {
            'success': False,
            'status_code': 400,
            'error': 'Missing or invalid X-Service-Timestamp header',
            'service_name': service_name,
            'nonce': nonce,
        }

    now = datetime.utcnow()
    now_epoch = time.time()
    window_seconds = _service_replay_window_seconds()
    drift = abs((now - request_ts).total_seconds())
    if drift > window_seconds:
        return {
            'success': False,
            'status_code': 401,
            'error': f'Service timestamp outside allowed replay window ({window_seconds}s)',
            'service_name': service_name,
            'nonce': nonce,
            'request_timestamp': request_ts,
        }

    request_hash = _hash_payload({
        'service_name': service_name,
        'path': request.path,
        'method': request.method,
        'payload': payload or {},
        'timestamp': request_ts.isoformat(),
    })

    expires_at = now + timedelta(seconds=window_seconds)

    # Primary dedupe store: DB table.
    try:
        existing = ServiceReplayNonceGuard.query.filter_by(
            service_name=service_name,
            nonce=nonce,
        ).first()
        if existing and existing.expires_at and existing.expires_at >= now:
            return {
                'success': False,
                'status_code': 409,
                'error': 'Replay detected: nonce already used in active replay window',
                'service_name': service_name,
                'nonce': nonce,
                'request_timestamp': request_ts,
            }

        # Best-effort cleanup keeps dedupe table bounded.
        ServiceReplayNonceGuard.query.filter(
            ServiceReplayNonceGuard.expires_at < now
        ).delete(synchronize_session=False)

        if existing:
            existing.request_hash = request_hash
            existing.request_timestamp = request_ts
            existing.expires_at = expires_at
        else:
            db.session.add(ServiceReplayNonceGuard(
                service_name=service_name,
                nonce=nonce,
                request_hash=request_hash,
                request_timestamp=request_ts,
                expires_at=expires_at,
            ))
        db.session.commit()

        return {
            'success': True,
            'mode': 'db',
            'service_name': service_name,
            'nonce': nonce,
            'request_timestamp': request_ts,
            'request_hash': request_hash,
        }
    except Exception as exc:
        db.session.rollback()
        logger.debug('Service replay DB guard fallback engaged: %s', exc)

    # Fallback dedupe store: in-memory cache.
    cache_key = f'{service_name}:{nonce}'
    with _SERVICE_REPLAY_LOCK:
        _cleanup_service_replay_cache(now_epoch)
        existing_expiry = _SERVICE_REPLAY_CACHE.get(cache_key)
        if existing_expiry and existing_expiry > now_epoch:
            return {
                'success': False,
                'status_code': 409,
                'error': 'Replay detected: nonce already used in active replay window',
                'service_name': service_name,
                'nonce': nonce,
                'request_timestamp': request_ts,
            }
        _SERVICE_REPLAY_CACHE[cache_key] = now_epoch + window_seconds

    return {
        'success': True,
        'mode': 'memory_fallback',
        'service_name': service_name,
        'nonce': nonce,
        'request_timestamp': request_ts,
        'request_hash': request_hash,
    }


def _record_service_principal_audit(
    actor: Dict[str, Any],
    response_status: int,
    outcome: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    required_scope: str = 'actual-load:ingest',
    nonce: Optional[str] = None,
    request_timestamp: Optional[datetime] = None,
    replay_blocked: bool = False,
    rate_limited: bool = False,
    latency_ms: Optional[float] = None,
) -> None:
    """Write service-principal audit row; fallback to memory if DB unavailable."""
    if (actor or {}).get('actor_type') != 'service_account':
        return

    service_name = str(actor.get('service_name') or 'unknown_service')
    payload = {
        'service_name': service_name,
        'endpoint': request.path,
        'method': request.method,
        'required_scope': required_scope,
        'nonce': nonce,
        'request_timestamp': request_timestamp.isoformat() if request_timestamp else None,
        'response_status': int(response_status),
        'outcome': str(outcome),
        'replay_blocked': bool(replay_blocked),
        'rate_limited': bool(rate_limited),
        'latency_ms': latency_ms,
        'details_json': json.dumps(details or {}, default=str),
        'ip_address': request.remote_addr,
        'created_at': datetime.utcnow().isoformat(),
    }

    try:
        db.session.add(ServicePrincipalAuditLog(
            service_name=payload['service_name'],
            endpoint=payload['endpoint'],
            method=payload['method'],
            required_scope=payload['required_scope'],
            nonce=payload['nonce'],
            request_timestamp=request_timestamp,
            response_status=payload['response_status'],
            outcome=payload['outcome'],
            replay_blocked=payload['replay_blocked'],
            rate_limited=payload['rate_limited'],
            latency_ms=payload['latency_ms'],
            details_json=payload['details_json'],
            ip_address=payload['ip_address'],
        ))
        db.session.commit()
        return
    except Exception as exc:
        db.session.rollback()
        logger.debug('Service principal audit DB fallback engaged: %s', exc)

    with _SERVICE_REPLAY_LOCK:
        _SERVICE_AUDIT_FALLBACK.append(payload)
        if len(_SERVICE_AUDIT_FALLBACK) > 500:
            del _SERVICE_AUDIT_FALLBACK[:-500]


def _read_service_principal_audit(service_name: Optional[str], status_code: Optional[int], limit: int) -> List[Dict[str, Any]]:
    """Read principal audit rows from DB, with memory fallback."""
    safe_limit = max(1, min(limit, 200))

    try:
        query = ServicePrincipalAuditLog.query
        if service_name:
            query = query.filter(ServicePrincipalAuditLog.service_name == service_name)
        if status_code is not None:
            query = query.filter(ServicePrincipalAuditLog.response_status == int(status_code))
        rows = query.order_by(ServicePrincipalAuditLog.created_at.desc()).limit(safe_limit).all()
        out = []
        for row in rows:
            item = row.to_dict()
            try:
                item['details'] = json.loads(item.get('details_json') or '{}')
            except Exception:
                item['details'] = {}
            out.append(item)
        return out
    except Exception:
        pass

    with _SERVICE_REPLAY_LOCK:
        items = list(_SERVICE_AUDIT_FALLBACK)

    if service_name:
        items = [item for item in items if item.get('service_name') == service_name]
    if status_code is not None:
        items = [item for item in items if int(item.get('response_status', 0)) == int(status_code)]

    items = sorted(items, key=lambda x: x.get('created_at') or '', reverse=True)
    trimmed = items[:safe_limit]
    out = []
    for item in trimmed:
        clone = dict(item)
        try:
            clone['details'] = json.loads(clone.get('details_json') or '{}')
        except Exception:
            clone['details'] = {}
        out.append(clone)
    return out


def _hash_payload(payload: Any) -> str:
    try:
        serialized = json.dumps(payload, sort_keys=True, default=str)
    except Exception:
        serialized = str(payload)
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def _extract_predicted_load_mw(result: Dict[str, Any]) -> Optional[float]:
    if not isinstance(result, dict):
        return None
    for key in ('predicted_avg_mw', 'predicted_load_mw', 'forecast_load_mw'):
        value = _as_float(result.get(key))
        if value is not None:
            return value
    return None


def _infer_horizon_hours(request_data: Dict[str, Any], result: Dict[str, Any]) -> int:
    hours = _as_float((request_data or {}).get('horizon_hours'))
    if hours is None:
        for key in ('days', 'prediction_days', 'timeframe'):
            days = _as_float((request_data or {}).get(key))
            if days is not None:
                hours = days * 24.0
                break
    if hours is None:
        for key in ('days', 'prediction_days', 'timeframe'):
            days = _as_float((result or {}).get(key))
            if days is not None:
                hours = days * 24.0
                break
    if hours is None:
        hours = 24.0
    return int(max(1, min(24 * 14, round(hours))))


def _persist_forecast_ledger_entry(
    result: Dict[str, Any],
    request_data: Dict[str, Any],
    default_location: str,
    default_method: str,
) -> Optional[Dict[str, Any]]:
    """Persist forecast output for auditability and deterministic feedback linking."""
    if not isinstance(result, dict) or not result.get('success'):
        return None

    predicted = _extract_predicted_load_mw(result)
    if predicted is None:
        return None

    location = str(
        result.get('model_region')
        or (request_data or {}).get('region')
        or (request_data or {}).get('location')
        or default_location
        or 'default'
    ).strip() or 'default'

    method = str(result.get('method') or default_method)
    horizon_hours = _infer_horizon_hours(request_data or {}, result)
    actor = get_request_actor()
    actor_id = _as_int(actor.get('actor_id'))
    actor_type = str(actor.get('actor_type') or 'session_user')

    model_info = (result.get('model_info') or {}) if isinstance(result.get('model_info'), dict) else {}
    model_path = str(result.get('model_path') or model_info.get('model_path') or '') or None
    model_version = str(
        result.get('model_version')
        or model_info.get('version')
        or model_info.get('model_type')
        or ''
    ) or None

    features_payload = {
        'forecast_temp': (request_data or {}).get('forecast_temp'),
        'forecast_humidity': (request_data or {}).get('forecast_humidity'),
        'forecast_solar': (request_data or {}).get('forecast_solar'),
        'forecast_wind': (request_data or {}).get('forecast_wind'),
        'forecast_rain': (request_data or {}).get('forecast_rain'),
        'forecast_cloud': (request_data or {}).get('forecast_cloud'),
        'belnder_forecast': (request_data or {}).get('belnder_forecast'),
        'is_holiday': (request_data or {}).get('is_holiday'),
        'season': (request_data or {}).get('season'),
        'days': (request_data or {}).get('days')
        or (request_data or {}).get('prediction_days')
        or (request_data or {}).get('timeframe'),
    }

    try:
        forecast_row = LoadForecast(
            location=location,
            forecast_datetime=datetime.now(),
            horizon_hours=horizon_hours,
            method=method,
            predicted_load_mw=float(predicted),
        )
        db.session.add(forecast_row)
        db.session.flush()

        audit_row = LoadForecastAudit(
            forecast_id=forecast_row.id,
            region=(location or 'default').strip().lower(),
            model_path=model_path,
            model_version=model_version,
            features_hash=_hash_payload(features_payload),
            request_fingerprint=_hash_payload(request_data or {}),
            actor_type=actor_type,
            actor_id=actor_id,
        )
        db.session.add(audit_row)
        db.session.commit()

        return {
            'forecast_id': forecast_row.id,
            'forecast_datetime': forecast_row.forecast_datetime.isoformat() if forecast_row.forecast_datetime else None,
            'horizon_hours': forecast_row.horizon_hours,
            'model_path': audit_row.model_path,
            'model_version': audit_row.model_version,
            'features_hash': audit_row.features_hash,
        }
    except Exception as exc:
        db.session.rollback()
        logger.warning('⚠️ Failed to persist forecast ledger entry: %s', exc)
        return None


def _resolve_forecast_for_actual_submission(
    payload: Dict[str, Any],
    region_hint: str,
) -> Dict[str, Any]:
    """Resolve a forecast row deterministically via forecast_id or composite key."""
    forecast_id = _as_int((payload or {}).get('forecast_id'))
    if forecast_id is not None:
        forecast_row = db.session.get(LoadForecast, forecast_id)
        if forecast_row is None:
            return {
                'success': False,
                'status_code': 404,
                'error': f'forecast_id {forecast_id} was not found',
            }
        return {
            'success': True,
            'record': forecast_row,
            'match_method': 'forecast_id',
            'matcher_inputs': {'forecast_id': forecast_id},
        }

    composite_dt = _as_iso_datetime((payload or {}).get('forecast_datetime'))
    horizon_hours = _as_int((payload or {}).get('horizon_hours'))

    if composite_dt is None or horizon_hours is None:
        return {
            'success': False,
            'status_code': 400,
            'error': (
                'Provide forecast_id or all composite keys: '
                'region, forecast_datetime, horizon_hours'
            ),
        }

    region_key = (region_hint or '').strip().lower()
    rows = (
        LoadForecast.query
        .filter(func.lower(LoadForecast.location) == region_key)
        .filter(LoadForecast.horizon_hours == horizon_hours)
        .filter(
            LoadForecast.forecast_datetime >= (composite_dt - timedelta(minutes=1)),
            LoadForecast.forecast_datetime <= (composite_dt + timedelta(minutes=1)),
        )
        .order_by(LoadForecast.forecast_datetime.desc())
        .limit(2)
        .all()
    )

    if not rows:
        return {
            'success': False,
            'status_code': 404,
            'error': 'No forecast matched region + forecast_datetime + horizon_hours',
        }
    if len(rows) > 1:
        return {
            'success': False,
            'status_code': 409,
            'error': 'Ambiguous forecast match for provided composite key',
        }

    return {
        'success': True,
        'record': rows[0],
        'match_method': 'composite_key',
        'matcher_inputs': {
            'region': region_key,
            'forecast_datetime': composite_dt.isoformat(),
            'horizon_hours': horizon_hours,
        },
    }


def _get_actual_link_by_forecast_id(forecast_id: int) -> Optional[ForecastActualLoadLink]:
    try:
        return ForecastActualLoadLink.query.filter_by(forecast_id=int(forecast_id)).first()
    except Exception:
        return None


def _persist_forecast_actual_link(
    forecast_row: LoadForecast,
    actual_load_mw: float,
    match_method: str,
    matcher_inputs: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    predicted = _as_float(forecast_row.predicted_load_mw)
    actual = _as_float(actual_load_mw)
    if predicted is None or actual is None or actual <= 0:
        return None

    try:
        actor = get_request_actor()
        actor_type = str(actor.get('actor_type') or 'session_user')

        row = ForecastActualLoadLink(
            forecast_id=forecast_row.id,
            region=(forecast_row.location or 'default').strip().lower(),
            forecast_datetime=forecast_row.forecast_datetime,
            horizon_hours=int(forecast_row.horizon_hours or 24),
            predicted_load_mw=float(predicted),
            actual_load_mw=float(actual),
            error_pct=round(abs(actual - predicted) / actual, 6),
            match_method=match_method,
            matcher_inputs_json=json.dumps(matcher_inputs or {}, sort_keys=True),
            ingested_by=actor_type,
            ingested_by_id=_as_int(actor.get('actor_id')),
        )
        db.session.add(row)
        db.session.commit()
        return row.to_dict()
    except Exception as exc:
        db.session.rollback()
        logger.warning('⚠️ Failed to persist forecast actual link: %s', exc)
        return None


def _persist_forecast_health_snapshot(region: str, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Persist a forecast health metrics snapshot for historical trend tracking."""
    if not metrics or not metrics.get('available'):
        return None

    try:
        snapshot = ForecastHealthSnapshot(
            region=(region or 'all').strip().lower(),
            sample_count=int(metrics.get('sample_count') or 0),
            high_load_threshold_mw=_as_float(metrics.get('high_load_threshold_mw')),
            peak_error_pct=_as_float(metrics.get('peak_error_pct')),
            bias_mw=_as_float(metrics.get('bias_mw')),
            bias_pct=_as_float(metrics.get('bias_pct')),
            high_load_miss_rate_pct=_as_float(metrics.get('high_load_miss_rate_pct')),
            mape_pct=_as_float(metrics.get('mape_pct')),
            rmse_mw=_as_float(metrics.get('rmse_mw')),
        )
        db.session.add(snapshot)
        db.session.commit()
        return snapshot.to_dict()
    except Exception as exc:
        db.session.rollback()
        logger.warning('⚠️ Failed to persist forecast health snapshot: %s', exc)
        return None


def _fetch_forecast_health_snapshots(region: str = 'all', limit: int = 20) -> List[Dict[str, Any]]:
    """Read recent snapshot history for the forecast health endpoint."""
    safe_limit = max(1, min(int(limit or 20), 200))
    query = ForecastHealthSnapshot.query

    region_key = (region or 'all').strip().lower()
    if region_key != 'all':
        query = query.filter_by(region=region_key)

    rows = (
        query.order_by(ForecastHealthSnapshot.captured_at.desc())
        .limit(safe_limit)
        .all()
    )
    return [row.to_dict() for row in rows]


def _parse_forecast_health_thresholds(args) -> Dict[str, float]:
    """Parse alert thresholds from query params with environment defaults."""

    def _value(arg_key: str, env_key: str, default: float) -> float:
        raw = args.get(arg_key)
        if raw is None:
            raw = os.getenv(env_key)
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            parsed = float(default)
        return max(parsed, 0.0)

    def _value_int(arg_key: str, env_key: str, default: int) -> int:
        raw = args.get(arg_key)
        if raw is None:
            raw = os.getenv(env_key)
        try:
            parsed = int(raw)
        except (TypeError, ValueError):
            parsed = int(default)
        return max(parsed, 1)

    return {
        'high_load_miss_rate_pct': _value(
            'high_load_miss_rate_alert_pct',
            'FORECAST_HEALTH_ALERT_HIGH_LOAD_MISS_RATE_PCT',
            15.0,
        ),
        'peak_error_pct': _value(
            'peak_error_alert_pct',
            'FORECAST_HEALTH_ALERT_PEAK_ERROR_PCT',
            12.0,
        ),
        'abs_bias_pct': _value(
            'abs_bias_alert_pct',
            'FORECAST_HEALTH_ALERT_ABS_BIAS_PCT',
            8.0,
        ),
        'mape_pct': _value(
            'mape_alert_pct',
            'FORECAST_HEALTH_ALERT_MAPE_PCT',
            10.0,
        ),
        'degraded_share_pct': _value(
            'degraded_share_alert_pct',
            'FORECAST_HEALTH_ALERT_DEGRADED_SHARE_PCT',
            25.0,
        ),
        'min_sample_count': _value_int(
            'min_sample_count_alert',
            'FORECAST_HEALTH_ALERT_MIN_SAMPLE_COUNT',
            20,
        ),
    }


def _build_forecast_health_status_flags(metrics: Dict[str, Any], thresholds: Dict[str, float]) -> Dict[str, Any]:
    """Build alert flags from current metrics against configured thresholds."""

    available = bool(metrics.get('available')) if isinstance(metrics, dict) else False
    if not available:
        return {
            'available': False,
            'overall_status': 'insufficient_data',
            'has_alerts': False,
            'active_alerts': [],
            'flags': {
                'high_load_miss_rate_alert': False,
                'peak_error_alert': False,
                'abs_bias_alert': False,
                'mape_alert': False,
                'degraded_share_alert': False,
                'low_sample_count_alert': True,
            },
        }

    sample_count = int(metrics.get('sample_count') or 0)

    miss_rate = _as_float(metrics.get('high_load_miss_rate_pct')) or 0.0
    peak_error = _as_float(metrics.get('peak_error_pct')) or 0.0
    bias_pct = abs(_as_float(metrics.get('bias_pct')) or 0.0)
    mape_pct = _as_float(metrics.get('mape_pct')) or 0.0
    degraded_share = _as_float(metrics.get('degraded_share_pct')) or 0.0

    flags = {
        'high_load_miss_rate_alert': miss_rate > thresholds['high_load_miss_rate_pct'],
        'peak_error_alert': peak_error > thresholds['peak_error_pct'],
        'abs_bias_alert': bias_pct > thresholds['abs_bias_pct'],
        'mape_alert': mape_pct > thresholds['mape_pct'],
        'degraded_share_alert': degraded_share > thresholds['degraded_share_pct'],
        'low_sample_count_alert': sample_count < int(thresholds['min_sample_count']),
    }

    active_alerts = [name for name, value in flags.items() if value]

    severity_count = sum(
        1 for key, value in flags.items() if value and key != 'low_sample_count_alert'
    )
    if severity_count >= 2:
        overall_status = 'critical'
    elif severity_count == 1 or flags['low_sample_count_alert']:
        overall_status = 'warning'
    else:
        overall_status = 'ok'

    return {
        'available': True,
        'overall_status': overall_status,
        'has_alerts': bool(active_alerts),
        'active_alerts': active_alerts,
        'flags': flags,
    }


@api.route('/forecast/actual-load', methods=['POST'])
@csrf.exempt
@require_auth_or_service(required_scope='actual-load:ingest')
def forecast_submit_actual_load():
    """Submit actual load observations to close the forecast feedback loop."""
    start_ts = time.time()
    actor = get_request_actor()
    service_rate_key = None
    replay_meta: Dict[str, Any] = {}

    def _audit_service(status_code: int, outcome: str, details: Optional[Dict[str, Any]] = None, *, replay_blocked: bool = False, rate_limited: bool = False):
        _record_service_principal_audit(
            actor=actor,
            response_status=status_code,
            outcome=outcome,
            details=details,
            nonce=replay_meta.get('nonce'),
            request_timestamp=replay_meta.get('request_timestamp'),
            replay_blocked=replay_blocked,
            rate_limited=rate_limited,
            latency_ms=round((time.time() - start_ts) * 1000.0, 3),
        )

    if not (PRODUCTION_GUARDS and observability):
        _audit_service(503, 'observability_unavailable', {'error': 'Forecast observability unavailable'})
        return jsonify({
            'success': False,
            'error': 'Forecast observability is not available',
        }), 503

    data = request.get_json(silent=True) or {}

    if actor.get('actor_type') == 'service_account':
        service_name = str(actor.get('service_name') or 'unknown_service').strip()
        service_rate_key = f'service:{service_name}'
        if PRODUCTION_GUARDS and rate_limiter:
            allowed, rl_info = rate_limiter.check(service_rate_key, 'service_ingestion')
            if not allowed:
                _audit_service(429, 'rate_limited', rl_info, rate_limited=True)
                return jsonify({'success': False, **rl_info}), 429

        replay_meta = _validate_service_replay_guard(actor, data)
        if not replay_meta.get('success'):
            code = int(replay_meta.get('status_code') or 400)
            _audit_service(
                code,
                'replay_validation_failed',
                {'error': replay_meta.get('error')},
                replay_blocked=(code == 409),
            )
            return jsonify({
                'success': False,
                'error': replay_meta.get('error') or 'Replay validation failed',
            }), code

    region = str(data.get('region') or data.get('location') or 'default').strip() or 'default'

    try:
        actual_load = _as_float(data.get('actual_load_mw'))
        if actual_load is None or actual_load <= 0:
            _audit_service(400, 'validation_failed', {'error': 'actual_load_mw must be positive'})
            return jsonify({
                'success': False,
                'error': 'actual_load_mw must be a positive numeric value',
            }), 400

        resolution = _resolve_forecast_for_actual_submission(data, region)
        if not resolution.get('success'):
            code = int(resolution.get('status_code') or 400)
            _audit_service(code, 'forecast_resolution_failed', {'error': resolution.get('error')})
            return jsonify({
                'success': False,
                'error': resolution.get('error') or 'Unable to resolve forecast record',
            }), code

        forecast_row = resolution['record']
        forecast_id = int(forecast_row.id)
        resolved_predicted = _as_float(forecast_row.predicted_load_mw)
        if resolved_predicted is None:
            _audit_service(500, 'resolved_prediction_invalid', {'forecast_id': forecast_id})
            return jsonify({
                'success': False,
                'error': 'Resolved forecast has invalid predicted_load_mw',
            }), 500

        provided_predicted = _as_float(data.get('predicted_load_mw'))
        if provided_predicted is not None and abs(provided_predicted - resolved_predicted) > 1e-6:
            _audit_service(409, 'prediction_mismatch', {'forecast_id': forecast_id})
            return jsonify({
                'success': False,
                'error': 'predicted_load_mw does not match resolved forecast prediction',
                'forecast_id': forecast_id,
                'resolved_predicted_load_mw': resolved_predicted,
            }), 409

        existing_link = _get_actual_link_by_forecast_id(forecast_id)
        if existing_link is not None:
            _audit_service(409, 'already_linked', {'forecast_id': forecast_id}, replay_blocked=False)
            return jsonify({
                'success': False,
                'error': 'Forecast already has an attached actual load',
                'forecast_id': forecast_id,
                'existing_link': existing_link.to_dict(),
            }), 409

        high_load_quantile = _as_float(data.get('high_load_quantile'))
        window_size = data.get('window_size', 200)
        try:
            window_size = int(window_size)
        except (TypeError, ValueError):
            window_size = 200

        features = data.get('features') if isinstance(data.get('features'), dict) else {
            'forecast_temp': data.get('forecast_temp'),
            'forecast_humidity': data.get('forecast_humidity'),
            'forecast_solar': data.get('forecast_solar'),
            'forecast_wind': data.get('forecast_wind'),
            'forecast_rain': data.get('forecast_rain'),
            'forecast_cloud': data.get('forecast_cloud'),
            'is_holiday': data.get('is_holiday'),
            'days': data.get('days'),
        }

        region = str(forecast_row.location or region).strip().lower() or 'default'

        submission = observability.record_actual_load_observation(
            region=region,
            actual_load_mw=actual_load,
            predicted_load_mw=resolved_predicted,
            forecast_id=forecast_id,
            forecast_datetime=forecast_row.forecast_datetime.isoformat() if forecast_row.forecast_datetime else None,
            horizon_hours=int(forecast_row.horizon_hours or 24),
            method='forecast_actual_ingestion',
            features=features,
            degraded_mode=bool(data.get('degraded_mode')),
        )

        if not submission.get('success'):
            _audit_service(400, 'submission_failed', {'submission': submission})
            return jsonify(submission), 400

        link_payload = _persist_forecast_actual_link(
            forecast_row=forecast_row,
            actual_load_mw=float(actual_load),
            match_method=resolution.get('match_method') or 'forecast_id',
            matcher_inputs=resolution.get('matcher_inputs') or {},
        )

        metrics = observability.compute_forecast_health_metrics(
            region=submission.get('region', region),
            window_size=window_size,
            high_load_quantile=high_load_quantile if high_load_quantile is not None else 0.90,
        )
        snapshot = _persist_forecast_health_snapshot(submission.get('region', region), metrics)

        _audit_service(200, 'ingestion_success', {'forecast_id': forecast_id, 'link_persisted': bool(link_payload)})
        return jsonify({
            'success': True,
            'forecast_id': forecast_id,
            'match_method': resolution.get('match_method') or 'forecast_id',
            'submission': submission,
            'forecast_actual_link': link_payload,
            'link_persisted': bool(link_payload),
            'forecast_health': metrics,
            'snapshot': snapshot,
        }), 200
    finally:
        if service_rate_key and PRODUCTION_GUARDS and rate_limiter:
            try:
                rate_limiter.release(service_rate_key)
            except Exception:
                pass


@api.route('/forecast/health', methods=['GET'])
@require_auth
def forecast_health_status():
    """Return current business forecast quality metrics and recent snapshots."""
    if not (PRODUCTION_GUARDS and observability):
        return jsonify({
            'success': False,
            'error': 'Forecast observability is not available',
        }), 503

    region = request.args.get('region', 'all')
    window_size = request.args.get('window_size', 200)
    high_load_quantile = request.args.get('high_load_quantile', 0.90)
    snapshot_limit = request.args.get('snapshot_limit', 20)

    try:
        window_size = int(window_size)
    except (TypeError, ValueError):
        window_size = 200

    try:
        high_load_quantile = float(high_load_quantile)
    except (TypeError, ValueError):
        high_load_quantile = 0.90

    try:
        snapshot_limit = int(snapshot_limit)
    except (TypeError, ValueError):
        snapshot_limit = 20

    thresholds = _parse_forecast_health_thresholds(request.args)

    metrics = observability.compute_forecast_health_metrics(
        region=region,
        window_size=window_size,
        high_load_quantile=high_load_quantile,
    )
    status_flags = _build_forecast_health_status_flags(metrics, thresholds)
    if isinstance(metrics, dict):
        metrics['status_flags'] = status_flags
        metrics['alert_thresholds'] = thresholds

    snapshots = _fetch_forecast_health_snapshots(
        region=region,
        limit=snapshot_limit,
    )

    return jsonify({
        'success': True,
        'region': (region or 'all').strip().lower(),
        'forecast_health': metrics,
        'status_flags': status_flags,
        'alert_thresholds': thresholds,
        'snapshots': snapshots,
        'snapshot_count': len(snapshots),
        'generated_at': datetime.now().isoformat(),
    }), 200


@api.route('/weather/ensemble-status', methods=['GET'])
@require_auth
def get_ensemble_status():
    """Return status of the ensemble prediction service."""
    try:
        ws = get_weather_service()
        status = ws.get_ensemble_status() if ws else {"available": False}
        return jsonify({"success": True, "ensemble_status": status,
                        "timestamp": datetime.now().isoformat()}), 200

    except Exception as e:
        logger.error("❌ Ensemble status error: %s", str(e))
        return jsonify({"error": str(e), "success": False}), 500


# ---------------------------------------------------------------------------
# Production monitoring endpoints
# ---------------------------------------------------------------------------

@api.route('/monitoring/dashboard', methods=['GET'])
@require_auth
def monitoring_dashboard():
    """
    Real-time MLOps monitoring dashboard.

    Returns:
      - prediction latency percentiles (p50 / p95 / p99)
      - success / cache-hit rates
      - method breakdown
      - circuit breaker states
      - rate limiter stats
    """
    try:
        payload = {
            "predictions": observability.get_dashboard_metrics() if PRODUCTION_GUARDS else {},
            "circuit_breakers": circuit_breakers.get_all_status() if PRODUCTION_GUARDS else {},
            "rate_limiter": rate_limiter.get_stats() if PRODUCTION_GUARDS else {},
            "guards_active": PRODUCTION_GUARDS,
            "timestamp": datetime.now().isoformat(),
        }
        return jsonify({"success": True, **payload}), 200

    except Exception as e:
        logger.error("❌ Monitoring dashboard error: %s", e)
        return jsonify({"error": str(e), "success": False}), 500


@api.route('/monitoring/circuit-breakers/<string:breaker_name>/reset', methods=['POST'])
@require_auth
def reset_circuit_breaker(breaker_name: str):
    """
    Manually reset a circuit breaker to CLOSED state.

    Path param:
      breaker_name — one of: lm_studio, rag_service, langgraph, ensemble
    """
    if not PRODUCTION_GUARDS:
        return jsonify({"error": "Production guards not active"}), 503

    cb = circuit_breakers.get(breaker_name)
    if cb is None:
        return jsonify({
            "error": f"Unknown breaker '{breaker_name}'",
            "valid_names": ["lm_studio", "rag_service", "langgraph", "ensemble"],
        }), 404

    cb.reset()
    logger.info("🔄 Circuit breaker '%s' manually reset by user %s",
                breaker_name, session.get('user_id'))
    return jsonify({
        "success": True,
        "breaker": breaker_name,
        "new_state": cb.get_status()["state"],
        "timestamp": datetime.now().isoformat(),
    }), 200


@api.route('/monitoring/rate-limiter/reset/<string:user_id>', methods=['POST'])
@require_auth
def reset_rate_limit_user(user_id: str):
    """Admin: clear rate-limit bucket for a specific user_id."""
    if not PRODUCTION_GUARDS:
        return jsonify({"error": "Production guards not active"}), 503

    rate_limiter.reset_user(user_id)
    logger.info("🔄 Rate limit reset for user '%s' by admin %s",
                user_id, session.get('user_id'))
    return jsonify({
        "success": True,
        "cleared_user": user_id,
        "timestamp": datetime.now().isoformat(),
    }), 200


@api.route('/monitoring/service-principal-audit', methods=['GET'])
@require_auth
def monitoring_service_principal_audit():
    """Admin endpoint for principal-level service ingestion audit records."""
    actor_id = _coerce_user_id(session.get('user_id'))
    actor = db.session.get(User, actor_id) if actor_id is not None else None
    admin_check = _require_admin(actor)
    if admin_check is not None:
        return admin_check

    service_name = str(request.args.get('service_name') or '').strip() or None

    raw_status = request.args.get('status_code')
    try:
        status_code = int(raw_status) if raw_status is not None else None
    except (TypeError, ValueError):
        status_code = None

    try:
        limit = int(request.args.get('limit', 50))
    except (TypeError, ValueError):
        limit = 50

    rows = _read_service_principal_audit(
        service_name=service_name,
        status_code=status_code,
        limit=limit,
    )

    return jsonify({
        'success': True,
        'service_name': service_name,
        'status_code_filter': status_code,
        'count': len(rows),
        'rows': rows,
        'generated_at': datetime.now().isoformat(),
    }), 200


# ---------------------------------------------------------------------------
# Electricity load models
"""Electricity load model services.

Historically the app used a GradientBoosting pkl via
backend.electricity_model_service. A RandomForest model trained on the
experiments multi-year dataset now replaces it as the primary service.

Both services expose the same public API so routes can call
predict_for_weather(...) and get_model_info() uniformly. The helpers
below return whichever implementation we need.
"""


def _get_gb_electricity_model():
    """Lazy import for the legacy GradientBoosting model service."""
    try:
        from backend.electricity_model_service import electricity_model
        return electricity_model
    except Exception as exc:
        logger.error("⚡ Could not load electricity_model_service: %s", exc)
        return None


def _get_rf_electricity_model():
    """Lazy import for the RandomForest model service (now primary)."""
    try:
        from backend.random_forest_electricity_service import rf_electricity_model
        return rf_electricity_model
    except Exception as exc:
        logger.error(
            "⚡ Could not load random_forest_electricity_service: %s", exc
        )
        return None


def _get_primary_electricity_model():
    """Return the primary electricity model service (RF by default)."""
    # For now we always treat RF as the primary implementation. If needed,
    # this helper can later look at an env var or config flag.
    em = _get_rf_electricity_model()
    if em is not None and em.is_available():
        return em
    # Fallback to legacy GB model if RF is unavailable.
    gb = _get_gb_electricity_model()
    return gb


def _record_electricity_prediction_observability(result: dict, request_data: dict, default_method: str) -> None:
    """Capture prediction events for drift monitoring and retrain policy."""
    if not (PRODUCTION_GUARDS and observability and isinstance(result, dict)):
        return
    if not result.get("success"):
        return

    try:
        predicted = result.get("predicted_avg_mw")
        if predicted is None:
            predicted = result.get("predicted_load_mw")
        if predicted is None:
            return

        observability.record_load_prediction(
            region=(
                result.get("model_region")
                or request_data.get("location")
                or request_data.get("region")
                or "default"
            ),
            predicted_load_mw=float(predicted),
            actual_load_mw=request_data.get("actual_load_mw"),
            forecast_id=_as_int(result.get("forecast_id")),
            forecast_datetime=result.get("forecast_datetime"),
            horizon_hours=_as_int(result.get("horizon_hours")),
            degraded_mode=bool(result.get("degraded_mode")),
            method=result.get("method") or default_method,
            features={
                "forecast_temp": request_data.get("forecast_temp"),
                "forecast_humidity": request_data.get("forecast_humidity"),
                "forecast_solar": request_data.get("forecast_solar"),
                "forecast_wind": request_data.get("forecast_wind"),
                "forecast_rain": request_data.get("forecast_rain"),
                "forecast_cloud": request_data.get("forecast_cloud"),
                "belnder_forecast": request_data.get("belnder_forecast"),
                "is_holiday": request_data.get("is_holiday"),
                "days": request_data.get("days"),
            },
        )
    except Exception as obs_exc:
        logger.warning("⚠️ Failed to record electricity observability trace: %s", obs_exc)


@api.route('/weather/predict-electricity', methods=['POST'])
@csrf.exempt
@require_auth
def predict_electricity_load():
    """
    Predict electricity load using the trained pkl model (no CSV needed).

    Request JSON:
        location          str   (informational, not used by model)
        days              int   1-14  default 7
        forecast_temp     float °C
        forecast_humidity float %
        forecast_solar    float kWh/m²/day
        forecast_wind     float m/s
        forecast_rain     float mm
        forecast_cloud    float 0-10
        season            str   Spring|Summer|Autumn|Winter
        belnder_forecast  float demand forecast MW  (optional)
        is_holiday        int   0|1
        datetime_str      str   ISO format (default: now)

    Response JSON:
        success           bool
        method            "electricity_model_pkl"
        predicted_load_mw float
        confidence_band   [lower, upper]
        confidence_level  High|Medium|Low
        prediction        str  (human-readable summary)
        model_info        dict
    """
    data = request.get_json(silent=True) or {}

    location = data.get("location", "Tokyo")
    days     = min(int(data.get("days", 7)), 14)

    user_id = session.get('user_id')
    logger.info(
        "⚡ Electricity prediction request user_id=%s location=%s days=%s",
        user_id,
        location,
        days,
    )

    em = _get_primary_electricity_model()
    if em is None:
        logger.error(
            "⚡ Electricity model unavailable for user_id=%s (service import failed)",
            user_id,
        )
        return jsonify({
            "success": False,
            "error": (
                "Electricity model not available. Ensure the RandomForest "
                "experiment artifact is trained, or fall back to the legacy "
                "GradientBoosting model."
            ),
        }), 503

    try:
        result = em.predict_for_weather(
            location=location,
            days=days,
            forecast_temp=float(data.get("forecast_temp", 20.0)),
            forecast_humidity=float(data.get("forecast_humidity", 65.0)),
            forecast_solar=float(data.get("forecast_solar", 4.5)),
            forecast_wind=float(data.get("forecast_wind", 6.0)),
            forecast_rain=float(data.get("forecast_rain", 4.8)),
            forecast_cloud=float(data.get("forecast_cloud", 3.3)),
            season=data.get("season", "Autumn"),
            is_holiday=int(data.get("is_holiday", 0)),
            belnder_forecast=float(data.get("belnder_forecast", 1076.5)),
        )

        if result.get("success"):
            model_type = str(
                (result.get("model_info") or {}).get("model_type", "")
            ).lower()
            if "randomforest" in model_type:
                result["method"] = "electricity_model_rf_primary"
            elif "gradientboosting" in model_type:
                result["method"] = "electricity_model_gb_legacy"

            ledger_entry = _persist_forecast_ledger_entry(
                result=result,
                request_data=data,
                default_location=location,
                default_method=result.get("method") or "electricity_model_primary",
            )
            if ledger_entry:
                result.update(ledger_entry)

        _record_electricity_prediction_observability(
            result=result,
            request_data=data,
            default_method="electricity_model_primary",
        )

        if result.get("success"):
            logger.info(
                "⚡ Electricity prediction success user_id=%s location=%s days=%s avg_mw=%s",
                user_id,
                location,
                days,
                result.get("predicted_avg_mw"),
            )
        else:
            logger.error(
                "⚡ Electricity prediction failed user_id=%s error=%s",
                user_id,
                result.get("error"),
            )

        return jsonify(result), 200 if result.get("success") else 500

    except Exception as e:
        logger.error("⚡ Electricity load prediction error: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@api.route('/weather/electricity-model-status', methods=['GET'])
@require_auth
def electricity_model_status():
    """Return metadata for both RF (primary) and legacy GB models.

    Frontends primarily care about the currently active model but having both
    blocks here makes debugging and comparisons easier.
    """

    rf = _get_rf_electricity_model()
    gb = _get_gb_electricity_model()

    payload = {"success": True}

    if rf is not None:
        payload["rf_model"] = rf.get_model_info()
    else:
        payload["rf_model"] = {"available": False, "error": "RF service import failed"}

    if gb is not None:
        payload["gb_model"] = gb.get_model_info()
    else:
        payload["gb_model"] = {"available": False, "error": "GB service import failed"}

    # Expose a simple primary alias (RF preferred when available)
    primary = rf if rf is not None and rf.is_available() else gb
    payload["primary"] = primary.get_model_info() if primary is not None else {
        "available": False,
        "error": "No electricity model available",
    }

    return jsonify(payload), 200


@api.route('/weather/predict-electricity-rf', methods=['POST'])
@csrf.exempt
@require_auth
def predict_electricity_load_rf():
    """Predict electricity load using the experimental RF model.

    This mirrors /weather/predict-electricity but delegates to the
    RandomForest-based service that is trained on the experiments
    synthetic/multi-year dataset. The request/response schema is kept
    compatible so the frontend can switch between endpoints based on a
    simple mode toggle.
    """

    data = request.get_json(silent=True) or {}

    user_id = session.get('user_id')
    logger.info(
        "⚡ RF electricity prediction request user_id=%s payload_keys=%s",
        user_id,
        sorted(list(data.keys())),
    )

    # Frontend may send region + horizon_hours; map to the fields that the
    # service expects (location + days). Horizon is clamped to [1, 14].
    location = data.get("location") or data.get("region") or "Tokyo"

    horizon_hours = data.get("horizon_hours")
    try:
        horizon_hours = float(horizon_hours) if horizon_hours is not None else 24.0
    except (TypeError, ValueError):
        horizon_hours = 24.0

    days = int(max(1, min(14, round(horizon_hours / 24.0) or 1)))

    em = _get_rf_electricity_model()
    if em is None:
        logger.error(
            "⚡ RF electricity model unavailable for user_id=%s (service import failed)",
            user_id,
        )
        return jsonify({
            "success": False,
            "error": (
                "RF electricity model not available. Run: "
                "python -m experiments.japan_existing_weather_electricity.03_train_electricity_model"
            ),
        }), 503

    try:
        result = em.predict_for_weather(
            location=location,
            days=days,
            forecast_temp=float(data.get("forecast_temp", 20.0)),
            forecast_humidity=float(data.get("forecast_humidity", 65.0)),
            forecast_solar=float(data.get("forecast_solar", 4.5)),
            forecast_wind=float(data.get("forecast_wind", 6.0)),
            forecast_rain=float(data.get("forecast_rain", 4.8)),
            forecast_cloud=float(data.get("forecast_cloud", 3.3)),
            season=data.get("season", "Autumn"),
            is_holiday=int(data.get("is_holiday", 0)),
            belnder_forecast=float(data.get("belnder_forecast", 1076.5)),
        )
        if result.get("success"):
            result["method"] = "electricity_model_rf_experiment"
            ledger_entry = _persist_forecast_ledger_entry(
                result=result,
                request_data=data,
                default_location=location,
                default_method=result.get("method") or "electricity_model_rf_experiment",
            )
            if ledger_entry:
                result.update(ledger_entry)
            logger.info(
                "⚡ RF electricity prediction success user_id=%s location=%s days=%s avg_mw=%s",
                user_id,
                location,
                days,
                result.get("predicted_avg_mw"),
            )
        else:
            logger.error(
                "⚡ RF electricity prediction failed user_id=%s error=%s",
                user_id,
                result.get("error"),
            )

        _record_electricity_prediction_observability(
            result=result,
            request_data=data,
            default_method="electricity_model_rf_experiment",
        )

        return jsonify(result), 200 if result.get("success") else 500

    except Exception as e:
        logger.error("⚡ RF electricity load prediction error: %s", e, exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@api.route('/weather/predict-electricity-gb', methods=['POST'])
@csrf.exempt
@require_auth
def predict_electricity_load_gb():
    """Predict electricity load using the legacy GradientBoosting model."""

    data = request.get_json(silent=True) or {}

    user_id = session.get('user_id')
    logger.info(
        "⚡ GB electricity prediction request user_id=%s payload_keys=%s",
        user_id,
        sorted(list(data.keys())),
    )

    location = data.get("location") or data.get("region") or "Tokyo"

    horizon_hours = data.get("horizon_hours")
    try:
        horizon_hours = float(horizon_hours) if horizon_hours is not None else 24.0
    except (TypeError, ValueError):
        horizon_hours = 24.0

    days = int(max(1, min(14, round(horizon_hours / 24.0) or 1)))

    em = _get_gb_electricity_model()
    if em is None:
        logger.error(
            "⚡ GB electricity model unavailable for user_id=%s (service import failed)",
            user_id,
        )
        return jsonify({
            "success": False,
            "error": (
                "Legacy GB electricity model not available. Ensure "
                "data/electricity_load_model.pkl exists."
            ),
        }), 503

    try:
        result = em.predict_for_weather(
            location=location,
            days=days,
            forecast_temp=float(data.get("forecast_temp", 20.0)),
            forecast_humidity=float(data.get("forecast_humidity", 65.0)),
            forecast_solar=float(data.get("forecast_solar", 4.5)),
            forecast_wind=float(data.get("forecast_wind", 6.0)),
            forecast_rain=float(data.get("forecast_rain", 4.8)),
            forecast_cloud=float(data.get("forecast_cloud", 3.3)),
            season=data.get("season", "Autumn"),
            is_holiday=int(data.get("is_holiday", 0)),
            belnder_forecast=float(data.get("belnder_forecast", 1076.5)),
        )

        if result.get("success"):
            result["method"] = "electricity_model_gb_legacy"
            ledger_entry = _persist_forecast_ledger_entry(
                result=result,
                request_data=data,
                default_location=location,
                default_method=result.get("method") or "electricity_model_gb_legacy",
            )
            if ledger_entry:
                result.update(ledger_entry)
            logger.info(
                "⚡ GB electricity prediction success user_id=%s location=%s days=%s avg_mw=%s",
                user_id,
                location,
                days,
                result.get("predicted_avg_mw"),
            )
        else:
            logger.error(
                "⚡ GB electricity prediction failed user_id=%s error=%s",
                user_id,
                result.get("error"),
            )

        _record_electricity_prediction_observability(
            result=result,
            request_data=data,
            default_method="electricity_model_gb_legacy",
        )

        return jsonify(result), 200 if result.get("success") else 500

    except Exception as e:
        logger.error("⚡ GB electricity load prediction error: %s", e, exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@api.route('/weather/electricity-model-status-rf', methods=['GET'])
@require_auth
def electricity_model_status_rf():
    """Return metadata and performance metrics for the RF experiment model."""
    em = _get_rf_electricity_model()
    if em is None:
        return jsonify({"success": False, "error": "Service unavailable"}), 503
    info = em.get_model_info()
    return jsonify({"success": True, **info}), 200


# ===========================================================================
# JMA SCRAPER ENDPOINTS  (/api/scraper/*)
# ===========================================================================

def _get_jma_scraper():
    """Lazy accessor for JMAScraperService singleton."""
    try:
        from backend.jma_scraper_service import get_jma_scraper
        return get_jma_scraper()
    except Exception as e:
        logger.warning("JMAScraperService unavailable: %s", e)
        return None


@api.route('/scraper/status', methods=['GET'])
@require_auth
def scraper_status():
    """
    GET /api/scraper/status
    Returns the current status of the JMA weather scraper service.
    """
    try:
        scraper = _get_jma_scraper()
        if scraper is None:
            return jsonify({
                "success": False,
                "error": "JMA Scraper service not available",
                "timestamp": datetime.now().isoformat()
            }), 503

        status = scraper.get_status()
        return jsonify({"success": True, **status}), 200

    except Exception as e:
        logger.error("❌ /api/scraper/status error: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@api.route('/scraper/run-now', methods=['POST'])
@csrf.exempt
@require_auth
def scraper_run_now():
    """
    POST /api/scraper/run-now
    Trigger an immediate scrape of all configured prefectures.
    Accepts optional JSON body: {"prefectures": ["Tokyo", "Osaka"]}
    """
    try:
        scraper = _get_jma_scraper()
        if scraper is None:
            return jsonify({"success": False, "error": "JMA Scraper not available"}), 503

        data = request.get_json(silent=True) or {}
        prefecture_filter = data.get("prefectures")  # None = all configured

        logger.info("🌐 Manual scrape triggered via API (prefectures=%s)", prefecture_filter)

        # Use the main SQLAlchemy session explicitly and optionally restrict
        # scraping to a subset of prefectures when provided.
        result = scraper.scrape_and_store(
            db_session=db.session,
            chroma_collection=None,  # Optional: pass a shared RAG collection
            prefecture_names=prefecture_filter,
        )

        return jsonify(result), 200

    except Exception as e:
        logger.error("❌ /api/scraper/run-now error: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@api.route('/scraper/latest/<prefecture>', methods=['GET'])
@require_auth
def scraper_get_latest(prefecture: str):
    """
    GET /api/scraper/latest/<prefecture>
    Fetch the latest JMA forecast data for a specific prefecture.
    Example: GET /api/scraper/latest/Tokyo
    """
    try:
        scraper = _get_jma_scraper()
        if scraper is None:
            return jsonify({"success": False, "error": "JMA Scraper not available"}), 503

        # Normalise casing
        prefecture = prefecture.strip().title()
        logger.info("📡 Fetching latest JMA data for: %s", prefecture)

        data = scraper.get_latest_for_prefecture(prefecture)
        if data is None:
            return jsonify({
                "success": False,
                "error": f"No data found for prefecture: {prefecture}",
                "available_prefectures": list(scraper.prefectures.keys())
            }), 404

        return jsonify({
            "success": True,
            "prefecture": prefecture,
            "forecast_days": len(data.get("forecasts", [])),
            "data": data,
            "timestamp": datetime.now().isoformat()
        }), 200

    except Exception as e:
        logger.error("❌ /api/scraper/latest/%s error: %s", prefecture, e)
        return jsonify({"success": False, "error": str(e)}), 500


@api.route('/scraper/prefectures', methods=['GET'])
@require_auth
def scraper_list_prefectures():
    """
    GET /api/scraper/prefectures
    Returns the list of configured prefectures and their JMA area codes.
    """
    try:
        from backend.jma_scraper_service import PREFECTURE_CONFIGS
        scraper = _get_jma_scraper()
        configured = list(scraper.prefectures.keys()) if scraper else []
        return jsonify({
            "success": True,
            "configured": configured,
            "available": list(PREFECTURE_CONFIGS.keys()),
            "timestamp": datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error("❌ /api/scraper/prefectures error: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500
