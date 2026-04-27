"""Flask application factory, global error handlers, and request lifecycle hooks."""

import os
import logging
import secrets
import time
import traceback
import uuid
from datetime import timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from dotenv import load_dotenv
from backend.infrastructure.logging_config import configure_logging

# Import application components
from backend.models import db
from backend.controllers import api
from backend.controllers.auth_controller import auth_bp
from backend.controllers.auth_api_controller import auth_api_bp
from backend.extensions import csrf
from backend.helpers.utils import is_truthy_env as _is_truthy_env
from backend.infrastructure.boot_hooks import run_boot_hooks

# Global flags for database readiness and last initialization error
IS_DB_READY = False
DB_INIT_ERROR = None

# Environment Variables & Logging
load_dotenv()
configure_logging()
logger = logging.getLogger(__name__)


def _request_prefers_json() -> bool:
    """Return True for /api/ paths, JSON bodies, or an ``application/json`` Accept header."""
    accept = (request.headers.get('Accept') or '').lower()
    return (
        request.path.startswith('/api/')
        or request.is_json
        or 'application/json' in accept
    )


def _error_details_enabled() -> bool:
    """Check ERROR_INCLUDE_DETAILS env vars to decide if tracebacks are shown."""
    if _is_truthy_env('ERROR_INCLUDE_DETAILS', 'false'):
        return True
    return _is_truthy_env('ERROR_INCLUDE_DETAILS_IN_DEV', 'false') and os.getenv('APP_ENV', os.getenv('FLASK_ENV', 'development')).strip().lower() == 'development'


def _format_html_error_response(status_code: int, title: str, message: str, trace_id: str, details: str | None = None):
    """Render a minimal HTML error page with status, message, and optional traceback."""
    detail_block = f"<pre style='white-space:pre-wrap'>{details}</pre>" if details else ''
    html = (
        '<!doctype html>'
        '<html><head><meta charset="utf-8"><title>Error</title></head>'
        '<body style="font-family:Segoe UI,Arial,sans-serif;padding:24px;">'
        f'<h1>{status_code} {title}</h1>'
        f'<p>{message}</p>'
        f'<p><strong>trace_id:</strong> {trace_id}</p>'
        f'{detail_block}'
        '</body></html>'
    )
    return html, status_code, {'Content-Type': 'text/html; charset=utf-8'}


def create_app():
    """Application factory: configure DB, JWT, CSRF, blueprints, and error handlers."""
    app = Flask(__name__,
                template_folder='frontend/templates',
                static_folder='frontend/static')
    CORS(app)

    # Database configuration — Local XAMPP MySQL
    DB_HOST = os.getenv('DB_HOST', 'localhost').strip()
    DB_PORT = os.getenv('DB_PORT', '3306').strip()
    DB_NAME = os.getenv('DB_NAME', 'electricity_load_db').strip()
    DB_USER = os.getenv('DB_USER', 'root').strip()
    DB_PASSWORD = os.getenv('DB_PASSWORD', '').strip()

    db_url = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    logger.info("🗄️ Database: %s@%s:%s/%s", DB_USER, DB_HOST, DB_PORT, DB_NAME)
    
    app.config['SQLALCHEMY_DATABASE_URI'] = db_url
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    # Connection timeout (10s) and pool settings
    app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
        "connect_args": {"connect_timeout": 30},
        "pool_pre_ping": True,
        "pool_recycle": 280
    }

    # Security posture: static fallback secrets are not allowed.
    # In local development we generate ephemeral secrets if env vars are absent.
    app_env = os.getenv('APP_ENV', os.getenv('FLASK_ENV', 'development')).strip().lower()
    is_production = app_env in {'production', 'staging'}

    def resolve_secret(env_name: str, display_name: str) -> str:
        value = (os.getenv(env_name) or '').strip()
        if value:
            return value
        if is_production:
            raise RuntimeError(f"Missing required secret: {env_name} ({display_name})")
        generated = secrets.token_urlsafe(48)
        logger.warning("⚠️ %s is not set; generated ephemeral %s for this process.", env_name, display_name)
        return generated

    app.config['APP_ENV'] = app_env
    app.config['SECRET_KEY'] = resolve_secret('FLASK_SECRET_KEY', 'Flask session secret')
    app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=7)
    app.config['JWT_SECRET_KEY'] = resolve_secret('JWT_SECRET_KEY', 'JWT signing secret')
    app.config['JWT_ACCESS_TOKEN_EXPIRES'] = timedelta(days=7)
    app.config['WTF_CSRF_SECRET_KEY'] = resolve_secret('CSRF_SECRET_KEY', 'CSRF secret')
    app.config['WTF_CSRF_TIME_LIMIT'] = None

    # Initialize extensions
    jwt = JWTManager(app)
    csrf.init_app(app)
    if os.getenv('API_CSRF_GLOBAL_EXEMPT', 'false').strip().lower() == 'true':
        logger.warning('⚠️ API_CSRF_GLOBAL_EXEMPT=true; all /api routes are CSRF-exempt (development-only mode).')
        csrf.exempt(api)
    else:
        logger.info('🛡️ Global API CSRF exemption is disabled; use targeted @csrf.exempt only where required.')
    db.init_app(app)

    # Synchronous DB table sync — ensures IS_DB_READY is set regardless of
    # entry point (python app.py, flask run, gunicorn, VS Code, etc.).
    with app.app_context():
        try:
            db.create_all()
            global IS_DB_READY, DB_INIT_ERROR
            IS_DB_READY = True
            DB_INIT_ERROR = None
            logger.info("✅ Database tables synchronized")
        except Exception as e:
            DB_INIT_ERROR = f"{type(e).__name__}: {e}"
            logger.error("❌ Database init failed: %s", DB_INIT_ERROR)

    # Context processors
    @app.context_processor
    def inject_current_user():
        """Template context: load User from session for all templates."""
        from flask import session
        from backend.models import User
        current_user = None
        if 'user_id' in session:
            try:
                current_user = db.session.get(User, session['user_id'])
            except Exception:
                pass
        return dict(current_user=current_user)
    
    @app.context_processor
    def inject_csrf_token():
        """Template context: expose ``generate_csrf`` for form tokens."""
        from flask_wtf.csrf import generate_csrf
        return dict(csrf_token=generate_csrf)

    # Blueprint registration
    app.register_blueprint(api, url_prefix='/api')
    app.register_blueprint(auth_bp, url_prefix='/auth')
    app.register_blueprint(auth_api_bp, url_prefix='/auth')

    # Root redirection
    @app.route('/')
    def index():
        """Redirect root to dashboard (if logged in) or login page."""
        from flask import session, redirect, url_for
        if 'user_id' in session:
            return redirect(url_for('auth.dashboard'))
        return redirect(url_for('auth.login'))

    # Serve favicon to prevent 404→500 cascade
    @app.route('/favicon.ico')
    def favicon():
        """Serve favicon.ico or return 204 to prevent 404-cascade in browsers."""
        favicon_path = os.path.join(app.static_folder, 'favicon.ico')
        if os.path.exists(favicon_path):
            return app.send_static_file('favicon.ico')
        # Return empty 204 so browsers stop retrying
        from flask import make_response
        return make_response('', 204)

    from flask_wtf.csrf import CSRFError

    @app.errorhandler(CSRFError)
    def handle_csrf_error(e):
        """Flash a session-expired message and redirect back on CSRF failure."""
        from flask import flash, redirect, url_for
        logger.warning("CSRF validation failed path=%s ip=%s: %s", request.path, request.remote_addr, e.description)
        flash('Your session expired. Please try again.', 'error')
        return redirect(request.url)

    @app.errorhandler(Exception)
    def handle_exception(e):
        """Global 500 handler with JSON/HTML content negotiation and trace_id."""
        from werkzeug.exceptions import HTTPException
        include_details = _error_details_enabled()
        wants_json = _request_prefers_json()
        trace_id = uuid.uuid4().hex

        if isinstance(e, HTTPException):
            status_code = int(e.code or 500)
            payload = {
                "error": e.name or "HTTP Error",
                "message": e.description or "Request failed.",
                "trace_id": trace_id,
                "db_ready": IS_DB_READY,
                "status_code": status_code,
            }
            if include_details:
                payload["exception_type"] = type(e).__name__
                payload["path"] = request.path

            logger.warning(
                "⚠️ HTTP error trace_id=%s status=%s path=%s message=%s",
                trace_id,
                status_code,
                request.path,
                payload["message"],
            )
            if wants_json:
                return jsonify(payload), status_code
            return _format_html_error_response(status_code, payload["error"], payload["message"], trace_id)

        payload = {
            "error": "Internal Server Error",
            "message": "An unexpected server error occurred.",
            "trace_id": trace_id,
            "db_ready": IS_DB_READY,
            "status_code": 500,
        }

        detail_text = None
        if include_details:
            payload["exception_type"] = type(e).__name__
            payload["exception_message"] = str(e)
            detail_text = traceback.format_exc()
            payload["traceback"] = detail_text

        logger.error("🔥 GLOBAL 500 ERROR trace_id=%s: %s", trace_id, str(e), exc_info=True)
        if wants_json:
            return jsonify(payload), 500

        if include_details:
            return _format_html_error_response(
                500,
                payload["error"],
                f"{payload['message']} ({payload['exception_type']}: {payload['exception_message']})",
                trace_id,
                details=detail_text,
            )
        return _format_html_error_response(500, payload["error"], payload["message"], trace_id)

    @app.before_request
    def _log_request_start():
        """Stamp request start time for latency logging in ``_log_request_end``."""
        request._start_time = time.time()
        if not request.path.startswith('/static'):
            logger.debug(">>> %s %s from %s", request.method, request.path, request.remote_addr)

    @app.after_request
    def _log_request_end(response):
        """Log method, path, status code, and elapsed ms for non-static requests."""
        if not request.path.startswith('/static'):
            elapsed = (time.time() - getattr(request, '_start_time', time.time())) * 1000
            logger.info(
                "<<< %s %s -> %d (%.1fms)",
                request.method, request.path, response.status_code, elapsed,
            )
        return response

    @app.before_request
    def check_db_ready():
        """Return 503 for API/POST requests when the database is not initialised."""
        # Allow health checks and static files without DB
        if request.path.startswith('/static') or request.path == '/health':
            return

        # If DB is not ready, and it's an API call or POST, return 503
        if not IS_DB_READY and (request.path.startswith('/api/') or request.method == 'POST'):
            logger.warning("503 DB not ready: %s %s", request.method, request.path)
            return jsonify({
                "error": "Service Temporarily Unavailable",
                "message": "The system is currently initializing the database. Please try again in a few seconds.",
                "db_ready": IS_DB_READY,
            }), 503

    @app.route('/health')
    def health():
        """Simple health check endpoint for Render and diagnostics."""
        status_code = 200 if IS_DB_READY else 503
        return jsonify({
            "status": "ok" if IS_DB_READY else "degraded",
            "db_ready": IS_DB_READY,
            "db_error_present": bool(DB_INIT_ERROR)
        }), status_code

    return app


app = create_app()


if __name__ == '__main__':
    debug_mode = _is_truthy_env('APP_DEBUG', os.getenv('FLASK_DEBUG', 'true'))
    run_boot_hooks(app, debug_mode=debug_mode, source='__main__')

    logger.info("Starting AI-Powered Electricity Load Forecasting App...")
    logger.info("=" * 60)
    logger.info("Web App: http://localhost:5000")
    logger.info("Auth:    http://localhost:5000/auth/login")
    logger.info("API:     http://localhost:5000/api/forecast")
    logger.info("DB:      XAMPP MySQL — electricity_load_db")
    logger.info("=" * 60)

    app.run(debug=debug_mode, port=5000, host='0.0.0.0')
