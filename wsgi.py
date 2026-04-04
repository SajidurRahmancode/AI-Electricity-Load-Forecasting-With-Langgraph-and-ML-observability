"""
wsgi.py — Gunicorn entry point.

CRITICAL: eventlet.monkey_patch() MUST be the very first thing that runs,
before any other import. This patches the standard socket/ssl/threading
modules so that blocking I/O (including requests.post to Groq) yields
control to the eventlet hub instead of blocking the whole worker process.

Without this, a blocking requests.post() call (e.g. to Groq API, which can
take 30-60 s) freezes the eventlet worker and gunicorn kills it with SIGKILL
after the timeout, producing:
  - WORKER TIMEOUT (pid:N)
  - OSError: [Errno 9] Bad file descriptor
"""

import eventlet
# Patch ALL stdlib modules (socket, ssl, select, threading, subprocess, os)
# before anything else is imported. This is the canonical fix for
# "blocking call in eventlet worker" timeouts.
eventlet.monkey_patch(all=True)

# Also patch the 'requests' library's underlying urllib3 connection pool
# so that DNS lookups and HTTPS connections yield to eventlet.
try:
    import eventlet.green.urllib3
    import urllib3
    urllib3.connectionpool.HTTPConnectionPool = eventlet.green.urllib3.HTTPConnectionPool  # type: ignore
    urllib3.connectionpool.HTTPSConnectionPool = eventlet.green.urllib3.HTTPSConnectionPool  # type: ignore
except Exception:
    pass  # Non-fatal — the monkey_patch(all=True) above covers most cases

import logging
import os
from backend.logging_config import configure_logging

configure_logging()
logger = logging.getLogger('wsgi')

logger.info("🚀 WSGI entry point starting (Python %s)", os.sys.version)

try:
    from app import app, socketio, run_boot_hooks
    logger.info("✅ App and SocketIO imported successfully")
    run_boot_hooks(app, debug_mode=False, source='wsgi')
except Exception as e:
    logger.error("❌ Failed to import app: %s", e, exc_info=True)
    raise

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info("🌐 Running locally on port %s", port)
    socketio.run(app, host='0.0.0.0', port=port)