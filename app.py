"""Flask application factory for POC.

Removed: wsgi/gunicorn boot hooks, JWT, auth_api_controller blueprint.
Kept: session auth, CSRF, DB init, blueprints for core POC features.
"""

import os
import logging
import secrets
import time
import traceback
import uuid
from datetime import timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv
from backend.infrastructure.logging_config import configure_logging

from backend.models import db
from backend.controllers import api
from backend.controllers.auth_controller import auth_bp
from backend.extensions import csrf
from backend.helpers.utils import is_truthy_env as _is_truthy_env

IS_DB_READY = False
DB_INIT_ERROR = None

load_dotenv()
configure_logging()
logger = logging.getLogger(__name__)


def _request_prefers_json() -> bool:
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


def create_app():
    app = Flask(__name__,
                template_folder='frontend/templates',
                static_folder='frontend/static')
    CORS(app)

    # Database configuration
    DB_HOST = os.getenv('DB_HOST', 'localhost').strip()
    DB_PORT = os.getenv('DB_PORT', '3306').strip()
    DB_NAME = os.getenv('DB_NAME', 'electricity_load_db').strip()
    DB_USER = os.getenv('DB_USER', 'root').strip()
    DB_PASSWORD = os.getenv('DB_PASSWORD', '').strip()

    db_url = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    logger.info("Database: %s@%s:%s/%s", DB_USER, DB_HOST, DB_PORT, DB_NAME)

    # Ensure the database itself exists before SQLAlchemy connects to it.
    # MySQL raises OperationalError 1049 if the DB doesn't exist; this block
    # handles a fresh environment without requiring a separate init step.
    try:
        import pymysql
        _conn = pymysql.connect(
            host=DB_HOST, port=int(DB_PORT),
            user=DB_USER, password=DB_PASSWORD,
            charset='utf8mb4',
        )
        with _conn.cursor() as _cur:
            _cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        _conn.commit()
        _conn.close()
        logger.info("Database '%s' ensured", DB_NAME)
    except Exception as _e:
        logger.warning("Could not auto-create database '%s': %s", DB_NAME, _e)

    app.config['SQLALCHEMY_DATABASE_URI'] = db_url
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
        "connect_args": {"connect_timeout": 30},
        "pool_pre_ping": True,
        "pool_recycle": 280,
    }

    # Secrets
    app_env = os.getenv('APP_ENV', 'development').strip().lower()
    is_production = app_env in {'production', 'staging'}

    def resolve_secret(env_name: str, display_name: str) -> str:
        value = (os.getenv(env_name) or '').strip()
        if value:
            return value
        if is_production:
            raise RuntimeError(f"Missing required secret: {env_name}")
        generated = secrets.token_urlsafe(48)
        logger.warning("%s not set; generated ephemeral secret for this process.", env_name)
        return generated

    app.config['APP_ENV'] = app_env
    app.config['SECRET_KEY'] = resolve_secret('FLASK_SECRET_KEY', 'Flask session secret')
    app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=7)
    app.config['WTF_CSRF_SECRET_KEY'] = resolve_secret('CSRF_SECRET_KEY', 'CSRF secret')
    app.config['WTF_CSRF_TIME_LIMIT'] = None

    # Extensions
    csrf.init_app(app)
    db.init_app(app)

    # DB table sync
    with app.app_context():
        try:
            db.create_all()
            global IS_DB_READY, DB_INIT_ERROR
            IS_DB_READY = True
            DB_INIT_ERROR = None
            logger.info("Database tables synchronized")
        except Exception as e:
            DB_INIT_ERROR = f"{type(e).__name__}: {e}"
            logger.error("Database init failed: %s", DB_INIT_ERROR)

    # Context processors
    @app.context_processor
    def inject_current_user():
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
        from flask_wtf.csrf import generate_csrf
        return dict(csrf_token=generate_csrf)

    # Blueprints
    app.register_blueprint(api, url_prefix='/api')
    app.register_blueprint(auth_bp, url_prefix='/auth')

    @app.route('/')
    def index():
        from flask import session, redirect, url_for
        if 'user_id' in session:
            return redirect(url_for('auth.dashboard'))
        return redirect(url_for('auth.login'))

    @app.route('/favicon.ico')
    def favicon():
        favicon_path = os.path.join(app.static_folder, 'favicon.ico')
        if os.path.exists(favicon_path):
            return app.send_static_file('favicon.ico')
        from flask import make_response
        return make_response('', 204)

    from flask_wtf.csrf import CSRFError

    @app.errorhandler(CSRFError)
    def handle_csrf_error(e):
        from flask import flash, redirect
        flash('Your session expired. Please try again.', 'error')
        return redirect(request.url)

    @app.errorhandler(Exception)
    def handle_exception(e):
        from werkzeug.exceptions import HTTPException
        trace_id = uuid.uuid4().hex
        wants_json = _request_prefers_json()
        include_details = _error_details_enabled()

        if isinstance(e, HTTPException):
            status_code = int(e.code or 500)
            payload = {
                "error": e.name or "HTTP Error",
                "message": e.description or "Request failed.",
                "trace_id": trace_id,
                "status_code": status_code,
            }
            logger.warning("HTTP error %s %s: %s", status_code, request.path, payload["message"])
            if wants_json:
                return jsonify(payload), status_code
            return f"<h1>{status_code} {payload['error']}</h1><p>{payload['message']}</p>", status_code

        logger.error("GLOBAL 500 trace_id=%s: %s", trace_id, str(e), exc_info=True)

        if include_details:
            payload = {
                "error": "Internal Server Error",
                "message": str(e),
                "trace_id": trace_id,
                "exception_type": type(e).__name__,
                "exception_message": str(e),
                "traceback": traceback.format_exc(),
            }
        else:
            payload = {
                "error": "Internal Server Error",
                "message": "An unexpected server error occurred.",
                "trace_id": trace_id,
            }

        if wants_json:
            return jsonify(payload), 500

        if include_details:
            return f"<h1>500 Internal Server Error</h1><p>{str(e)}</p><p>trace_id: {trace_id}</p>", 500
        return f"<h1>500 Internal Server Error</h1><p>An unexpected server error occurred.</p><p>trace_id: {trace_id}</p>", 500

    @app.before_request
    def _log_request_start():
        request._start_time = time.time()

    @app.after_request
    def _log_request_end(response):
        if not request.path.startswith('/static'):
            elapsed = (time.time() - getattr(request, '_start_time', time.time())) * 1000
            logger.info("<<< %s %s -> %d (%.1fms)", request.method, request.path, response.status_code, elapsed)
        return response

    @app.before_request
    def check_db_ready():
        if request.path.startswith('/static') or request.path == '/health':
            return
        if not IS_DB_READY and (request.path.startswith('/api/') or request.method == 'POST'):
            return jsonify({
                "error": "Service Temporarily Unavailable",
                "message": "Database is initializing. Please try again shortly.",
            }), 503

    @app.route('/health')
    def health():
        status_code = 200 if IS_DB_READY else 503
        return jsonify({"status": "ok" if IS_DB_READY else "degraded", "db_ready": IS_DB_READY}), status_code

    return app


app = create_app()

if __name__ == '__main__':
    debug_mode = _is_truthy_env('APP_DEBUG', os.getenv('FLASK_DEBUG', 'true'))

    logger.info("Starting AI Electricity Load Forecasting POC")
    logger.info("Web:      http://localhost:5000")
    logger.info("Auth:     http://localhost:5000/auth/login")
    logger.info("Forecast: http://localhost:5000/auth/forecasts")

    app.run(debug=debug_mode, port=5000, host='0.0.0.0')