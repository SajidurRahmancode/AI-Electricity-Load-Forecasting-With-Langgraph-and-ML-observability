"""Runtime boot hooks: ML model warm-up.

Note: Database creation and table sync are handled unconditionally by
app.py (pymysql CREATE DATABASE IF NOT EXISTS + db.create_all()) on
every startup. No separate DB init hook is required here.
"""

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


def run_boot_hooks(flask_app, debug_mode: bool = False) -> bool:
    """Run optional runtime initialization hooks exactly once per process.

    Idempotent — subsequent calls are no-ops.  Conditionally runs DB sync
    and ML warm-up based on env vars.

    Args:
        flask_app: The Flask application instance.
        debug_mode: Whether Flask is in debug/reloader mode.

    Returns:
        ``True`` if hooks executed, ``False`` if skipped.
    """
    global _BOOT_HOOKS_COMPLETED
    import app as app_module

    if _BOOT_HOOKS_COMPLETED:
        logger.info("⏭️ Boot hooks already executed in this process; skipping duplicate run.")
        return False

    if not should_run_boot_hooks(debug_mode=debug_mode):
        return False

    logger.info("🔧 Running runtime boot hooks...")

    # DB creation is handled unconditionally by app.py at startup.

    if _is_truthy_env('WARMUP_MODELS_ON_BOOT', 'true'):
        logger.info("🔁 Warming electricity ML models on startup...")
        warmup_ml_models()
    else:
        logger.info("⏭️ WARMUP_MODELS_ON_BOOT=false; skipping ML model warmup.")

    _BOOT_HOOKS_COMPLETED = True
    return True
