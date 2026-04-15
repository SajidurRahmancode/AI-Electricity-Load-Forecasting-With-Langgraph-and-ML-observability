"""Centralized logging configuration for app/runtime modules.

Behaviour controlled by the ``ENV`` environment variable:
    ENV=dev   → DEBUG to console + daily-rotated file in logs/
    ENV=<any> → WARNING to console only (file logging disabled)

Log files are named ``logs/app_YYYY-MM-DD.log`` and rotated at midnight.
Up to 30 days of history are kept before old files are removed.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import threading
from datetime import datetime
from pathlib import Path

_LOGGING_LOCK = threading.Lock()
_LOGGING_CONFIGURED = False

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
_LOG_PREFIX = "app"
_BACKUP_COUNT = 30

_FMT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def _is_dev() -> bool:
    """Return True when ENV is explicitly set to 'dev'."""
    return os.getenv("ENV", "").strip().lower() == "dev"


def _daily_log_namer(default_name: str) -> str:
    """Rename rotated log files to ``app_YYYY-MM-DD.log`` format.

    ``TimedRotatingFileHandler`` produces names like ``app_2026-04-15.log.2026-04-14``
    on rotation.  This namer rewrites them to ``app_2026-04-14.log``.
    """
    # default_name looks like: /path/to/logs/app_2026-04-15.log.2026-04-14
    dir_name = os.path.dirname(default_name)
    # Extract the date suffix after the last dot
    parts = default_name.rsplit(".", 1)
    if len(parts) == 2 and len(parts[1]) == 10:
        # parts[1] is the date like "2026-04-14"
        return os.path.join(dir_name, f"{_LOG_PREFIX}_{parts[1]}.log")
    return default_name


def _daily_log_rotator(source: str, dest: str) -> None:
    """Rotate by renaming source → dest produced by namer."""
    if os.path.exists(source):
        if os.path.exists(dest):
            os.remove(dest)
        os.rename(source, dest)


def configure_logging() -> None:
    """Configure root logging once in an idempotent, thread-safe way.

    Call this as early as possible (before any ``getLogger`` usage).
    Subsequent calls are no-ops.
    """
    global _LOGGING_CONFIGURED

    with _LOGGING_LOCK:
        if _LOGGING_CONFIGURED:
            return

        dev_mode = _is_dev()
        root_level = logging.DEBUG if dev_mode else logging.WARNING
        fmt = logging.Formatter(_FMT, datefmt=_DATE_FMT)

        root = logging.getLogger()
        # Remove any pre-existing handlers to avoid duplicate output
        root.handlers.clear()
        root.setLevel(root_level)

        # ── Console handler (always) ──────────────────────────────────
        console = logging.StreamHandler()
        console.setLevel(root_level)
        console.setFormatter(fmt)
        root.addHandler(console)

        # ── File handler (only in dev) ────────────────────────────────
        if dev_mode:
            os.makedirs(_LOG_DIR, exist_ok=True)

            today = datetime.now().strftime("%Y-%m-%d")
            log_file = os.path.join(_LOG_DIR, f"{_LOG_PREFIX}_{today}.log")

            file_handler = logging.handlers.TimedRotatingFileHandler(
                filename=log_file,
                when="midnight",
                interval=1,
                backupCount=_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.namer = _daily_log_namer
            file_handler.rotator = _daily_log_rotator
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(fmt)
            root.addHandler(file_handler)

        # ── Reduce noisy third-party libraries ────────────────────────
        noisy_default = os.getenv("LOG_NOISY_LIB_LEVEL", "WARNING").strip().upper()
        noisy_level = getattr(logging, noisy_default, logging.WARNING)
        for noisy in ("sqlalchemy", "engineio", "socketio", "werkzeug",
                       "urllib3", "apscheduler"):
            logging.getLogger(noisy).setLevel(noisy_level)

        _LOGGING_CONFIGURED = True
