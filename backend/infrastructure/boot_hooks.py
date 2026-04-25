"""Runtime boot hooks: DB init, ML warm-up, observability hydration, scheduler starts."""

import os
import logging

from backend.helpers.utils import is_truthy_env as _is_truthy_env

logger = logging.getLogger(__name__)

_BOOT_HOOKS_COMPLETED = False
_JMA_SCHEDULER = None
_RETRAIN_SCHEDULER = None
_ACTUAL_LOAD_SCHEDULER = None


def should_run_boot_hooks(debug_mode: bool) -> bool:
    if not _is_truthy_env('RUN_BOOT_HOOKS', 'true'):
        logger.info("⏭️ RUN_BOOT_HOOKS=false; skipping runtime boot hooks.")
        return False

    if debug_mode and os.getenv('WERKZEUG_RUN_MAIN') != 'true':
        logger.info("⏭️ Skipping runtime boot hooks in debug reloader parent process.")
        return False

    return True


def initialize_database_and_tables(flask_app):
    """Ensure database and tables are ready (local XAMPP)."""
    import app as app_module
    from backend.models import db

    with flask_app.app_context():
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

            app_module.IS_DB_READY = True
            app_module.DB_INIT_ERROR = None
            logger.info("✅ Database ready!")
            return True
        except Exception as e:
            app_module.DB_INIT_ERROR = f"{type(e).__name__}: {str(e)}"
            logger.error("❌ Database setup error: %s — %s", type(e).__name__, str(e))
            return False


def warmup_ml_models():
    """Warm-load electricity models so joblib.load runs at startup."""
    try:
        from backend.services.primary_electricity_service import primary_electricity_model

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


def hydrate_observability_state():
    """Restore observability drift/retrain context from DB-backed snapshots."""
    try:
        from backend.infrastructure.ml_observability import observability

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


def run_boot_hooks(flask_app, debug_mode: bool = False, source: str = 'runtime') -> bool:
    """Run optional runtime initialization hooks exactly once per process."""
    global _BOOT_HOOKS_COMPLETED, _JMA_SCHEDULER, _RETRAIN_SCHEDULER, _ACTUAL_LOAD_SCHEDULER
    import app as app_module
    from backend.infrastructure import schedulers

    if _BOOT_HOOKS_COMPLETED and not _is_truthy_env('ALLOW_BOOT_HOOKS_RERUN', 'false'):
        logger.info("⏭️ Boot hooks already executed in this process; skipping duplicate run.")
        return False

    if not should_run_boot_hooks(debug_mode=debug_mode):
        return False

    logger.info("🔧 Running runtime boot hooks (source=%s)...", source)

    schedulers.init_app(flask_app)

    if _is_truthy_env('SYNC_DB_ON_BOOT', 'true'):
        logger.info("🔁 Performing synchronous database initialization on startup...")
        initialize_database_and_tables(flask_app)
    else:
        logger.info("⏭️ SYNC_DB_ON_BOOT=false; skipping automatic DB initialization.")

    if app_module.IS_DB_READY and _is_truthy_env('OBSERVABILITY_HYDRATE_ON_BOOT', 'true'):
        with flask_app.app_context():
            hydrate_observability_state()
    elif app_module.IS_DB_READY:
        logger.info("⏭️ OBSERVABILITY_HYDRATE_ON_BOOT=false; skipping observability hydration.")

    if _is_truthy_env('WARMUP_MODELS_ON_BOOT', 'true'):
        logger.info("🔁 Warming electricity ML models on startup...")
        warmup_ml_models()
    else:
        logger.info("⏭️ WARMUP_MODELS_ON_BOOT=false; skipping ML model warmup.")

    if app_module.IS_DB_READY:
        if _is_truthy_env('JMA_SCRAPE_ON_BOOT', 'false'):
            logger.info("🌐 Running initial JMA scrape on boot...")
            schedulers._run_jma_scrape_job()

        if _is_truthy_env('JMA_SCHEDULER_ON_BOOT', 'true'):
            if _JMA_SCHEDULER is None:
                _JMA_SCHEDULER = schedulers.start_jma_scheduler()
            else:
                logger.info("⏭️ JMA scheduler already running; skipping duplicate start.")
        else:
            logger.info("⏭️ JMA_SCHEDULER_ON_BOOT=false; skipping JMA scheduler start.")

        if _is_truthy_env('ENABLE_DRIFT_RETRAIN_AUTOMATION', 'true'):
            if _is_truthy_env('RETRAIN_SCHEDULER_ON_BOOT', 'true'):
                if _RETRAIN_SCHEDULER is None:
                    _RETRAIN_SCHEDULER = schedulers.start_retrain_scheduler()
                else:
                    logger.info("⏭️ Drift retrain scheduler already running; skipping duplicate start.")
            else:
                logger.info("⏭️ RETRAIN_SCHEDULER_ON_BOOT=false; skipping drift retrain scheduler.")
        else:
            logger.info("⏭️ ENABLE_DRIFT_RETRAIN_AUTOMATION=false; skipping drift retrain scheduler.")

        if _is_truthy_env('ACTUAL_LOAD_SCHEDULER_ON_BOOT', 'true'):
            if _ACTUAL_LOAD_SCHEDULER is None:
                _ACTUAL_LOAD_SCHEDULER = schedulers.start_actual_load_scheduler()
            else:
                logger.info("⏭️ Actual-load scheduler already running; skipping duplicate start.")

            if _is_truthy_env('ACTUAL_LOAD_INGEST_ON_BOOT', 'true'):
                logger.info("⚡ Running initial TEPCO actual-load ingestion on boot...")
                try:
                    schedulers._run_actual_load_ingestion_job()
                except Exception as exc:
                    logger.warning("⚠️ Boot actual-load ingestion failed (non-fatal): %s", exc)
        else:
            logger.info("⏭️ ACTUAL_LOAD_SCHEDULER_ON_BOOT=false; skipping actual-load scheduler.")
    else:
        logger.warning("⚠️ Skipping scheduler starts — DB not ready.")

    _BOOT_HOOKS_COMPLETED = True
    return True
