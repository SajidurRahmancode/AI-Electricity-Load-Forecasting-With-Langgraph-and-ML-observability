import os
import logging
import atexit
import secrets
import uuid
from datetime import timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from dotenv import load_dotenv

# Import application components
from backend.models import db
from backend.routes import api
from backend.auth import auth_bp
from backend.websocket_service import websocket_service
from backend.extensions import csrf

# Global flags for database readiness and last initialization error
IS_DB_READY = False
DB_INIT_ERROR = None

# Environment Variables & Logging
load_dotenv()
logger = logging.getLogger(__name__)
# Ensure basic logging is configured if not already
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO)

# Note: we intentionally only load the root .env for local XAMPP MySQL.
# backend/.env is reserved for optional/legacy cloud configs and is not
# auto-loaded to avoid confusing overrides during local development.

def create_app():
    """Application factory pattern"""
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
    
    # Lazy initialize WebSocket to prevent port binding hangs
    socketio = websocket_service.init_app(app, cors_allowed_origins="*")
    app.config['SOCKETIO'] = socketio

    # Context processors
    @app.context_processor
    def inject_current_user():
        from flask import session
        from backend.models import User
        current_user = None
        if 'user_id' in session:
            try:
                current_user = db.session.get(User, session['user_id'])
            except:
                pass
        return dict(current_user=current_user)
    
    @app.context_processor
    def inject_csrf_token():
        from flask_wtf.csrf import generate_csrf
        return dict(csrf_token=generate_csrf)

    # Blueprint registration
    app.register_blueprint(api, url_prefix='/api')
    app.register_blueprint(auth_bp, url_prefix='/auth')

    # Root redirection
    @app.route('/')
    def index():
        from flask import session, redirect, url_for
        if 'user_id' in session:
            return redirect(url_for('auth.dashboard'))
        return redirect(url_for('auth.login'))

    # Serve favicon to prevent 404→500 cascade
    @app.route('/favicon.ico')
    def favicon():
        import os as _os
        favicon_path = _os.path.join(app.static_folder, 'favicon.ico')
        if _os.path.exists(favicon_path):
            return app.send_static_file('favicon.ico')
        # Return empty 204 so browsers stop retrying
        from flask import make_response
        return make_response('', 204)

    @app.errorhandler(Exception)
    def handle_exception(e):
        # Pass through HTTP exceptions (404, 405, etc.) unchanged —
        # do NOT convert them to 500 errors.
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return e

        trace_id = uuid.uuid4().hex
        # Log the internal error with traceback
        logger.error("🔥 GLOBAL 500 ERROR trace_id=%s: %s", trace_id, str(e), exc_info=True)
        return jsonify({
            "error": "Internal Server Error",
            "message": "An unexpected server error occurred.",
            "trace_id": trace_id,
            "db_ready": IS_DB_READY,
        }), 500

    @app.before_request
    def check_db_ready():
        # Allow health checks and static files without DB
        if request.path.startswith('/static') or request.path == '/health':
            return

        # If DB is not ready, and it's an API call or POST, return 503
        if not IS_DB_READY and (request.path.startswith('/api/') or request.method == 'POST'):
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

    return app, socketio

def initialize_database_and_tables(app):
    """Ensure database and tables are ready (local XAMPP)"""
    global IS_DB_READY, DB_INIT_ERROR
    with app.app_context():
        try:
            logger.info("🔄 Initializing local XAMPP MySQL database...")
            try:
                from init_database import initialize_database
                if initialize_database():
                    db.create_all()
                    logger.info("✅ Tables synchronized via init_database!")
                else:
                    logger.warning("⚠️ init_database returned False, using create_all fallback")
                    db.create_all()
            except ImportError:
                logger.info("ℹ️ init_database not found — using db.create_all() directly")
                db.create_all()

            IS_DB_READY = True
            DB_INIT_ERROR = None
            logger.info("✅ Database ready!")
            return True
        except Exception as e:
            DB_INIT_ERROR = f"{type(e).__name__}: {str(e)}"
            logger.error("❌ Database setup error: %s — %s", type(e).__name__, str(e))
            return False

def warmup_ml_models():
    """Warm-load electricity models so joblib.load runs at startup."""
    try:
        from backend.electricity_model_service import electricity_model
        from backend.random_forest_electricity_service import rf_electricity_model

        for name, svc in [("GB", electricity_model), ("RF", rf_electricity_model)]:
            try:
                logger.info("🔁 Warming %s electricity model...", name)
                available = svc.is_available()
                if available:
                    logger.info("✅ %s electricity model warmup successful", name)
                else:
                    logger.warning("⚠️ %s electricity model not available during warmup", name)
            except Exception as exc:
                logger.warning("⚠️ %s electricity model warmup error: %s", name, exc)
    except Exception as exc:
        logger.warning("⚠️ ML model warmup skipped due to import error: %s", exc)


def warmup_load_forecast_service():
    """Pre-initialise the load forecast service so the first request doesn't time out."""
    try:
        from backend.routes import get_weather_service
        logger.info("🔁 Pre-warming Load Forecast service...")
        svc = get_weather_service()
        if svc is not None:
            logger.info("✅ Load Forecast service pre-warmed successfully.")
        else:
            logger.warning("⚠️ Load Forecast service pre-warm returned None.")
    except Exception as exc:
        logger.warning("⚠️ Load Forecast service pre-warm failed: %s", exc)


def hydrate_observability_state():
    """Restore observability drift/retrain context from DB-backed snapshots."""
    try:
        from backend.ml_observability import observability

        result = observability.hydrate_state_from_db()
        if result.get("success"):
            logger.info(
                "✅ Observability state hydrated: records=%s regions=%s",
                result.get("records_loaded", 0),
                len(result.get("regions_loaded") or []),
            )
        else:
            logger.info(
                "ℹ️ Observability hydration skipped: %s",
                result.get("reason", "no_reason"),
            )
    except Exception as exc:
        logger.warning("⚠️ Observability hydration failed: %s", exc)


# Create app and socketio
app, socketio = create_app()

# Final database sync before entering main loop
if os.getenv('SYNC_DB_ON_BOOT', 'true').lower() == 'true':
    logger.info("🔁 Performing synchronous database initialization on startup...")
    initialize_database_and_tables(app)
else:
    logger.info("⏭️ SYNC_DB_ON_BOOT=false; skipping automatic DB initialization.")

# Hydrate observability state before schedulers begin drift/retrain checks.
if IS_DB_READY and os.getenv('OBSERVABILITY_HYDRATE_ON_BOOT', 'true').lower() == 'true':
    with app.app_context():
        hydrate_observability_state()
elif IS_DB_READY:
    logger.info("⏭️ OBSERVABILITY_HYDRATE_ON_BOOT=false; skipping observability hydration.")

# Pre-warm load forecast service
if os.getenv('WARMUP_WEATHER_ON_BOOT', 'false').lower() == 'true':
    with app.app_context():
        warmup_load_forecast_service()
else:
    logger.info("⏭️ WARMUP_WEATHER_ON_BOOT=false; skipping load forecast service pre-warm.")

# Optional: warm-load ML models at startup to avoid first-request timeouts
if os.getenv('WARMUP_MODELS_ON_BOOT', 'true').lower() == 'true':
    logger.info("🔁 Warming electricity ML models on startup...")
    warmup_ml_models()
else:
    logger.info("⏭️ WARMUP_MODELS_ON_BOOT=false; skipping ML model warmup.")


# ---------------------------------------------------------------------------
# APScheduler — JMA scraper background job
# ---------------------------------------------------------------------------

def _run_jma_scrape_job():
    """APScheduler job: run a full JMA scrape inside the Flask app context."""
    with app.app_context():
        try:
            from backend.jma_scraper_service import get_jma_scraper
            scraper = get_jma_scraper()
            # Use the global SQLAlchemy session so each scheduled run persists
            # JMA snapshots into the jma_scraper_log table.
            from backend.models import db
            result = scraper.scrape_and_store(db_session=db.session)
            logger.info(
                "⏰ Scheduled JMA scrape done: %d prefectures in %.1fs",
                result.get("prefectures_scraped", 0),
                result.get("elapsed_seconds", 0)
            )
        except Exception as exc:
            logger.warning("⚠️ Scheduled JMA scrape failed: %s", exc)


def start_jma_scheduler():
    """Start APScheduler for periodic JMA weather scraping."""
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        interval = int(os.getenv("JMA_SCRAPER_INTERVAL_MINUTES", "30"))

        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            _run_jma_scrape_job,
            trigger="interval",
            minutes=interval,
            id="jma_scraper",
            replace_existing=True,
            max_instances=1,
        )
        scheduler.start()
        atexit.register(lambda: scheduler.shutdown(wait=False))
        logger.info(
            "✅ JMA scraper scheduler started — interval: every %d minutes", interval
        )
        return scheduler
    except ImportError:
        logger.warning(
            "⚠️ APScheduler not installed — periodic JMA scraping disabled. "
            "Install with: pip install apscheduler"
        )
        return None
    except Exception as exc:
        logger.warning("⚠️ Failed to start JMA scheduler: %s", exc)
        return None


def _run_drift_retrain_check_job():
    """APScheduler job: evaluate drift and trigger retraining when policy is breached."""
    with app.app_context():
        try:
            from backend.ml_observability import observability
            decision = observability.evaluate_retrain_need(region="all")

            if not decision.get("trigger_retrain"):
                logger.info("📉 Drift retrain check: no trigger")
                return

            from train_electricity_model import run_retrain_from_policy

            csv_path = os.getenv("RETRAIN_CSV_PATH", "data/Generated_electricity_load_japan_past365days.csv")
            real_data_path = os.getenv("RETRAIN_REAL_DATA_PATH") or None
            model_type = os.getenv("RETRAIN_MODEL_TYPE", "GradientBoosting")

            for region_key in decision.get("regions_triggered", []):
                region_name = region_key.title()
                try:
                    artifact = run_retrain_from_policy(
                        region=region_name,
                        real_data_path=real_data_path,
                        csv_path=csv_path,
                        model_type=model_type,
                    )
                    observability.register_retrain_result(
                        region=region_key,
                        success=True,
                        details={
                            "model_type": artifact.get("model_type"),
                            "trained_at": artifact.get("trained_at"),
                            "test_metrics": artifact.get("test_metrics"),
                        },
                    )
                    logger.info("✅ Drift-triggered retrain succeeded for region=%s", region_key)
                except Exception as retrain_exc:
                    observability.register_retrain_result(
                        region=region_key,
                        success=False,
                        details={"error": str(retrain_exc)},
                    )
                    logger.error(
                        "❌ Drift-triggered retrain failed for region=%s: %s",
                        region_key,
                        retrain_exc,
                    )
        except Exception as exc:
            logger.warning("⚠️ Drift retrain job failed: %s", exc)


def start_retrain_scheduler():
    """Start APScheduler for periodic drift checks and optional policy retraining."""
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        interval = int(os.getenv("RETRAIN_CHECK_INTERVAL_MINUTES", "60"))

        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            _run_drift_retrain_check_job,
            trigger="interval",
            minutes=interval,
            id="drift_retrain_policy",
            replace_existing=True,
            max_instances=1,
        )
        scheduler.start()
        atexit.register(lambda: scheduler.shutdown(wait=False))
        logger.info(
            "✅ Drift retrain scheduler started — interval: every %d minutes",
            interval,
        )
        return scheduler
    except ImportError:
        logger.warning(
            "⚠️ APScheduler not installed — drift retraining checks disabled. "
            "Install with: pip install apscheduler"
        )
        return None
    except Exception as exc:
        logger.warning("⚠️ Failed to start drift retrain scheduler: %s", exc)
        return None


# Start the scheduler (after DB is ready)
if IS_DB_READY:
    # Optional: run one scrape immediately on boot
    if os.getenv("JMA_SCRAPE_ON_BOOT", "false").lower() == "true":
        logger.info("🌐 Running initial JMA scrape on boot...")
        _run_jma_scrape_job()

    _scheduler = start_jma_scheduler()

    if os.getenv("ENABLE_DRIFT_RETRAIN_AUTOMATION", "true").lower() == "true":
        _retrain_scheduler = start_retrain_scheduler()
    else:
        logger.info("⏭️ ENABLE_DRIFT_RETRAIN_AUTOMATION=false; skipping drift retrain scheduler.")
else:
    logger.warning("⚠️ Skipping JMA scheduler start — DB not ready.")


if __name__ == '__main__':
    print("🚀 Starting AI-Powered Electricity Load Forecasting App...")
    print("=" * 60)
    print(f"🌐 Web App: http://localhost:5000")
    print(f"🔑 Auth:    http://localhost:5000/auth/login")
    print(f"📊 API:     http://localhost:5000/api/forecast")
    print(f"🗄️ DB:      XAMPP MySQL — electricity_load_db")
    print("=" * 60)

    socketio.run(app, debug=True, port=5000, host='0.0.0.0', allow_unsafe_werkzeug=True)
