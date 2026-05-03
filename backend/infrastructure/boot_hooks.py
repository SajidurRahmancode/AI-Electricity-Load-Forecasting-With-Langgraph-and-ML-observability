"""Runtime boot hooks: DB init and ML warm-up."""

import os
import logging

from backend.helpers.utils import is_truthy_env as _is_truthy_env

logger = logging.getLogger(__name__)

_BOOT_HOOKS_COMPLETED = False


def should_run_boot_hooks(debug_mode: bool) -> bool:
    """Check whether runtime boot hooks should execute.

    Returns ``False`` when ``RUN_BOOT_HOOKS=false`` or when running inside
    the Werkzeug reloader parent process (to avoid double execution).

    Args:
        debug_mode: Whether Flask debug/reloader is active.
    """
    if not _is_truthy_env('RUN_BOOT_HOOKS', 'true'):
        logger.info("⏭️ RUN_BOOT_HOOKS=false; skipping runtime boot hooks.")
        return False

    if debug_mode and os.getenv('WERKZEUG_RUN_MAIN') != 'true':
        logger.info("⏭️ Skipping runtime boot hooks in debug reloader parent process.")
        return False

    return True


def initialize_database_and_tables(flask_app):
    """Ensure database and tables are ready (local XAMPP).

    Runs ``db.create_all()`` inside an app context and sets the global
    ``app.IS_DB_READY`` / ``app.DB_INIT_ERROR`` flags.

    Args:
        flask_app: The Flask application instance.

    Returns:
        ``True`` on success, ``False`` on failure.
    """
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
    """Warm-load electricity models so ``joblib.load`` runs at startup.

    Triggers ``get_primary_electricity_model`` and calls ``is_available()`` to
    force deserialization into memory.
    """
    try:
        from backend.helpers.electricity_helpers import get_primary_electricity_model

        try:
            logger.info("🔁 Warming primary electricity model...")
            primary_electricity_model = get_primary_electricity_model()
            if primary_electricity_model is not None and primary_electricity_model.is_available():
                logger.info("✅ Primary electricity model warmup successful")
            else:
                logger.warning("⚠️ Primary electricity model not available during warmup")
        except Exception as exc:
            logger.warning("⚠️ Primary electricity model warmup error: %s", exc)
    except Exception as exc:
        logger.warning("⚠️ ML model warmup skipped due to import error: %s", exc)


def run_boot_hooks(flask_app, debug_mode: bool = False, source: str = 'runtime') -> bool:
    """Run optional runtime initialization hooks exactly once per process.

    Idempotent — subsequent calls are no-ops unless ``ALLOW_BOOT_HOOKS_RERUN``
    is set.  Conditionally runs DB sync and ML warm-up based on env vars.

    Args:
        flask_app: The Flask application instance.
        debug_mode: Whether Flask is in debug/reloader mode.
        source: Label for logging (e.g. ``"__main__"``, ``"gunicorn"``).

    Returns:
        ``True`` if hooks executed, ``False`` if skipped.
    """
    global _BOOT_HOOKS_COMPLETED
    import app as app_module

    if _BOOT_HOOKS_COMPLETED and not _is_truthy_env('ALLOW_BOOT_HOOKS_RERUN', 'false'):
        logger.info("⏭️ Boot hooks already executed in this process; skipping duplicate run.")
        return False

    if not should_run_boot_hooks(debug_mode=debug_mode):
        return False

    logger.info("🔧 Running runtime boot hooks (source=%s)...", source)

    if _is_truthy_env('SYNC_DB_ON_BOOT', 'true'):
        logger.info("🔁 Performing synchronous database initialization on startup...")
        initialize_database_and_tables(flask_app)
    else:
        logger.info("⏭️ SYNC_DB_ON_BOOT=false; skipping automatic DB initialization.")

    if _is_truthy_env('WARMUP_MODELS_ON_BOOT', 'true'):
        logger.info("🔁 Warming electricity ML models on startup...")
        warmup_ml_models()
    else:
        logger.info("⏭️ WARMUP_MODELS_ON_BOOT=false; skipping ML model warmup.")

    _BOOT_HOOKS_COMPLETED = True
    return True
