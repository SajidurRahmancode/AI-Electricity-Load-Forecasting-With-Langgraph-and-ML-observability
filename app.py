import os
import logging
import atexit
import secrets
import time
import traceback
import uuid
from datetime import timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from dotenv import load_dotenv
from backend.logging_config import configure_logging

# Import application components
from backend.models import db
from backend.routes import api
from backend.auth import auth_bp
from backend.websocket_service import websocket_service
from backend.extensions import csrf
from backend.utils import is_truthy_env as _is_truthy_env

# Global flags for database readiness and last initialization error
IS_DB_READY = False
DB_INIT_ERROR = None
_BOOT_HOOKS_COMPLETED = False
_JMA_SCHEDULER = None
_RETRAIN_SCHEDULER = None
_ACTUAL_LOAD_SCHEDULER = None

# Environment Variables & Logging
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
    if _is_truthy_env('ERROR_INCLUDE_DETAILS', 'false'):
        return True
    return _is_truthy_env('ERROR_INCLUDE_DETAILS_IN_DEV', 'false') and os.getenv('APP_ENV', os.getenv('FLASK_ENV', 'development')).strip().lower() == 'development'


def _format_html_error_response(status_code: int, title: str, message: str, trace_id: str, details: str | None = None):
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


def should_run_boot_hooks(debug_mode: bool) -> bool:
    if not _is_truthy_env('RUN_BOOT_HOOKS', 'true'):
        logger.info("⏭️ RUN_BOOT_HOOKS=false; skipping runtime boot hooks.")
        return False

    # In debug mode, run hooks only in the active reloader child process.
    if debug_mode and os.getenv('WERKZEUG_RUN_MAIN') != 'true':
        logger.info("⏭️ Skipping runtime boot hooks in debug reloader parent process.")
        return False

    return True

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
            except Exception:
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
        favicon_path = os.path.join(app.static_folder, 'favicon.ico')
        if os.path.exists(favicon_path):
            return app.send_static_file('favicon.ico')
        # Return empty 204 so browsers stop retrying
        from flask import make_response
        return make_response('', 204)

    from flask_wtf.csrf import CSRFError

    @app.errorhandler(CSRFError)
    def handle_csrf_error(e):
        from flask import flash, redirect, url_for
        logger.warning("CSRF validation failed path=%s ip=%s: %s", request.path, request.remote_addr, e.description)
        flash('Your session expired. Please try again.', 'error')
        return redirect(request.url)

    @app.errorhandler(Exception)
    def handle_exception(e):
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
        request._start_time = time.time()
        if not request.path.startswith('/static'):
            logger.debug(">>> %s %s from %s", request.method, request.path, request.remote_addr)

    @app.after_request
    def _log_request_end(response):
        if not request.path.startswith('/static'):
            elapsed = (time.time() - getattr(request, '_start_time', time.time())) * 1000
            logger.info(
                "<<< %s %s -> %d (%.1fms)",
                request.method, request.path, response.status_code, elapsed,
            )
        return response

    @app.before_request
    def check_db_ready():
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
        from backend.primary_electricity_service import primary_electricity_model

        for name, svc in [("Primary", primary_electricity_model)]:
            try:
                logger.info("🔁 Warming %s electricity model...", name)
                available = svc is not None and svc.is_available()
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


def run_boot_hooks(app: Flask, debug_mode: bool = False, source: str = 'runtime') -> bool:
    """Run optional runtime initialization hooks exactly once per process."""
    global _BOOT_HOOKS_COMPLETED, _JMA_SCHEDULER, _RETRAIN_SCHEDULER, _ACTUAL_LOAD_SCHEDULER

    if _BOOT_HOOKS_COMPLETED and not _is_truthy_env('ALLOW_BOOT_HOOKS_RERUN', 'false'):
        logger.info("⏭️ Boot hooks already executed in this process; skipping duplicate run.")
        return False

    if not should_run_boot_hooks(debug_mode=debug_mode):
        return False

    logger.info("🔧 Running runtime boot hooks (source=%s)...", source)

    # Final database sync before entering runtime loop
    if _is_truthy_env('SYNC_DB_ON_BOOT', 'true'):
        logger.info("🔁 Performing synchronous database initialization on startup...")
        initialize_database_and_tables(app)
    else:
        logger.info("⏭️ SYNC_DB_ON_BOOT=false; skipping automatic DB initialization.")

    # Hydrate observability state before schedulers begin drift/retrain checks.
    if IS_DB_READY and _is_truthy_env('OBSERVABILITY_HYDRATE_ON_BOOT', 'true'):
        with app.app_context():
            hydrate_observability_state()
    elif IS_DB_READY:
        logger.info("⏭️ OBSERVABILITY_HYDRATE_ON_BOOT=false; skipping observability hydration.")

    # Pre-warm load forecast service
    if _is_truthy_env('WARMUP_WEATHER_ON_BOOT', 'false'):
        with app.app_context():
            warmup_load_forecast_service()
    else:
        logger.info("⏭️ WARMUP_WEATHER_ON_BOOT=false; skipping load forecast service pre-warm.")

    # Optional: warm-load ML models at startup to avoid first-request timeouts
    if _is_truthy_env('WARMUP_MODELS_ON_BOOT', 'true'):
        logger.info("🔁 Warming electricity ML models on startup...")
        warmup_ml_models()
    else:
        logger.info("⏭️ WARMUP_MODELS_ON_BOOT=false; skipping ML model warmup.")

    # Start schedulers after DB readiness is confirmed.
    if IS_DB_READY:
        # Optional: run one scrape immediately on boot
        if _is_truthy_env('JMA_SCRAPE_ON_BOOT', 'false'):
            logger.info("🌐 Running initial JMA scrape on boot...")
            _run_jma_scrape_job()

        if _is_truthy_env('JMA_SCHEDULER_ON_BOOT', 'true'):
            if _JMA_SCHEDULER is None:
                _JMA_SCHEDULER = start_jma_scheduler()
            else:
                logger.info("⏭️ JMA scheduler already running; skipping duplicate start.")
        else:
            logger.info("⏭️ JMA_SCHEDULER_ON_BOOT=false; skipping JMA scheduler start.")

        if _is_truthy_env('ENABLE_DRIFT_RETRAIN_AUTOMATION', 'true'):
            if _is_truthy_env('RETRAIN_SCHEDULER_ON_BOOT', 'true'):
                if _RETRAIN_SCHEDULER is None:
                    _RETRAIN_SCHEDULER = start_retrain_scheduler()
                else:
                    logger.info("⏭️ Drift retrain scheduler already running; skipping duplicate start.")
            else:
                logger.info("⏭️ RETRAIN_SCHEDULER_ON_BOOT=false; skipping drift retrain scheduler.")
        else:
            logger.info("⏭️ ENABLE_DRIFT_RETRAIN_AUTOMATION=false; skipping drift retrain scheduler.")

        if _is_truthy_env('ACTUAL_LOAD_SCHEDULER_ON_BOOT', 'true'):
            if _ACTUAL_LOAD_SCHEDULER is None:
                _ACTUAL_LOAD_SCHEDULER = start_actual_load_scheduler()
            else:
                logger.info("⏭️ Actual-load scheduler already running; skipping duplicate start.")

            if _is_truthy_env('ACTUAL_LOAD_INGEST_ON_BOOT', 'true'):
                logger.info("⚡ Running initial TEPCO actual-load ingestion on boot...")
                try:
                    _run_actual_load_ingestion_job()
                except Exception as exc:
                    logger.warning("⚠️ Boot actual-load ingestion failed (non-fatal): %s", exc)
        else:
            logger.info("⏭️ ACTUAL_LOAD_SCHEDULER_ON_BOOT=false; skipping actual-load scheduler.")
    else:
        logger.warning("⚠️ Skipping scheduler starts — DB not ready.")

    _BOOT_HOOKS_COMPLETED = True
    return True


# Create app and socketio
app, socketio = create_app()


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


def _create_interval_scheduler(job_func, interval_minutes, job_id, label):
    """Create and start an APScheduler BackgroundScheduler with standard config."""
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            job_func,
            trigger="interval",
            minutes=interval_minutes,
            id=job_id,
            replace_existing=True,
            max_instances=1,
        )
        scheduler.start()
        atexit.register(lambda: scheduler.shutdown(wait=False))
        logger.info("✅ %s started — interval: every %d minutes", label, interval_minutes)
        return scheduler
    except ImportError:
        logger.warning(
            "⚠️ APScheduler not installed — %s disabled. Install with: pip install apscheduler",
            label,
        )
        return None
    except Exception as exc:
        logger.warning("⚠️ Failed to start %s: %s", label, exc)
        return None


def start_jma_scheduler():
    """Start APScheduler for periodic JMA weather scraping."""
    interval = int(os.getenv("JMA_SCRAPER_INTERVAL_MINUTES", "30"))
    return _create_interval_scheduler(_run_jma_scrape_job, interval, "jma_scraper", "JMA scraper scheduler")


def _run_drift_retrain_check_job():
    """APScheduler job: evaluate drift and trigger retraining when policy is breached."""
    with app.app_context():
        try:
            from backend.ml_observability import observability
            decision = observability.evaluate_retrain_need(region="all")

            if not decision.get("trigger_retrain"):
                logger.info("📉 Drift retrain check: no trigger")
                return

            try:
                from backend.build_real_training_data import build_real_training_csv
                etl_result = build_real_training_csv(region="tokyo")
                if etl_result.get("success"):
                    logger.info(
                        "📊 Pre-retrain ETL: rebuilt CSV with %d rows, JMA coverage %.1f%%",
                        etl_result.get("row_count", 0),
                        etl_result.get("jma_coverage_pct", 0),
                    )
                else:
                    logger.info("📊 Pre-retrain ETL skipped: %s (will use existing CSV)", etl_result.get("reason", "unknown"))
            except Exception as etl_exc:
                logger.warning("⚠️ Pre-retrain ETL failed (non-fatal, using existing CSV): %s", etl_exc)

            from train_electricity_model import run_retrain_from_policy

            csv_path = os.getenv("RETRAIN_CSV_PATH", "data/Generated_electricity_load_japan_past365days.csv")
            real_data_path = os.getenv("RETRAIN_REAL_DATA_PATH", "data/real_training_data.csv") or None
            model_type = os.getenv("RETRAIN_MODEL_TYPE", "GradientBoosting")
            forward_features = _is_truthy_env("RETRAIN_FORWARD_FEATURES", "true")

            for region_key in decision.get("regions_triggered", []):
                region_name = region_key.title()
                try:
                    artifact = run_retrain_from_policy(
                        region=region_name,
                        real_data_path=real_data_path,
                        csv_path=csv_path,
                        model_type=model_type,
                        forward_features_only=forward_features,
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
    interval = int(os.getenv("RETRAIN_CHECK_INTERVAL_MINUTES", "60"))
    return _create_interval_scheduler(_run_drift_retrain_check_job, interval, "drift_retrain_policy", "Drift retrain scheduler")


# ---------------------------------------------------------------------------
# APScheduler — Auto-actual-load ingestion background job
# ---------------------------------------------------------------------------

def _persist_actual_load_records(records, region, source):
    """Save every TEPCO hourly record to ActualLoadRecord for training data."""
    from backend.models import db, ActualLoadRecord
    from datetime import date as date_type

    saved = 0
    for rec in records:
        rec_date = rec.get("date")
        hour = rec.get("hour")
        actual_mw = rec.get("actual_load_mw")
        if rec_date is None or hour is None or actual_mw is None:
            continue
        if isinstance(rec_date, str):
            rec_date = date_type.fromisoformat(rec_date)
        try:
            existing = ActualLoadRecord.query.filter_by(
                region=region, record_date=rec_date, hour=int(hour),
            ).first()
            if existing:
                continue
            db.session.add(ActualLoadRecord(
                region=region,
                record_date=rec_date,
                hour=int(hour),
                actual_load_mw=float(actual_mw),
                source=source,
            ))
            db.session.commit()
            saved += 1
        except Exception:
            db.session.rollback()
    return saved


def _run_actual_load_ingestion_job():
    """APScheduler job: fetch yesterday's actual demand and ingest into feedback loop."""
    with app.app_context():
        try:
            from backend.tepco_actual_load import fetch_tepco_actual_demand, ingest_actual_demand
            from backend.ml_observability import observability

            result = fetch_tepco_actual_demand()
            if not result.get("success"):
                logger.warning("⚠️ Actual load fetch failed: %s", result)
                return

            # Persist all hourly records for training data assembly
            saved = _persist_actual_load_records(
                result["records"],
                region="tokyo",
                source=result.get("source", "unknown"),
            )
            logger.info("💾 Persisted %d new actual-load records to ActualLoadRecord", saved)

            ingestion = ingest_actual_demand(
                records=result["records"],
                region="tokyo",
                observability=observability,
            )
            logger.info(
                "⏰ Auto actual-load ingestion done: %d/%d matched, source=%s, date=%s",
                ingestion.get("matched_and_ingested", 0),
                ingestion.get("total_records", 0),
                result.get("source", "unknown"),
                result.get("date", "unknown"),
            )

            # Rebuild real training CSV after new data is available
            try:
                from backend.build_real_training_data import build_real_training_csv
                etl_result = build_real_training_csv(region="tokyo")
                if etl_result.get("success"):
                    logger.info(
                        "📊 ETL rebuilt real training CSV: %d rows, JMA coverage %.1f%%",
                        etl_result.get("row_count", 0),
                        etl_result.get("jma_coverage_pct", 0),
                    )
                else:
                    logger.info("📊 ETL skipped: %s", etl_result.get("reason", "unknown"))
            except Exception as etl_exc:
                logger.warning("⚠️ ETL rebuild failed (non-fatal): %s", etl_exc)

        except Exception as exc:
            logger.warning("⚠️ Scheduled actual-load ingestion failed: %s", exc)


def start_actual_load_scheduler():
    """Start APScheduler for periodic actual-load ingestion from TEPCO."""
    interval = int(os.getenv("ACTUAL_LOAD_INTERVAL_MINUTES", "360"))
    return _create_interval_scheduler(_run_actual_load_ingestion_job, interval, "actual_load_ingestion", "Actual-load ingestion scheduler")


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

    socketio.run(app, debug=debug_mode, port=5000, host='0.0.0.0', allow_unsafe_werkzeug=True)
