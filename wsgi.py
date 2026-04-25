"""
wsgi.py — Gunicorn entry point.

CRITICAL: gevent monkey patching MUST run before any other imports so
blocking network calls yield cooperatively inside gevent workers.
"""

from gevent import monkey

# Patch stdlib modules before app import.
monkey.patch_all()

import logging
import os
from backend.infrastructure.logging_config import configure_logging

configure_logging()
logger = logging.getLogger('wsgi')

logger.info("🚀 WSGI entry point starting (Python %s)", os.sys.version)

try:
    from app import app, socketio
    from backend.infrastructure.boot_hooks import run_boot_hooks
    logger.info("✅ App and SocketIO imported successfully")
    run_boot_hooks(app, debug_mode=False, source='wsgi')
except Exception as e:
    logger.error("❌ Failed to import app: %s", e, exc_info=True)
    raise

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info("🌐 Running locally on port %s", port)
    socketio.run(app, host='0.0.0.0', port=port)