"""Centralized logging configuration for app/runtime modules.

Behaviour controlled by the ``ENV`` environment variable:
    ENV=dev   → DEBUG to console + file in logs/app.log
    ENV=<any> → WARNING to console only (file logging disabled)
"""

from __future__ import annotations

import logging
import os
import threading

_LOGGING_LOCK = threading.Lock()
_LOGGING_CONFIGURED = False

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")

_FMT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def _is_dev() -> bool:
    """Return True when ENV is explicitly set to 'dev'."""
    return os.getenv("ENV", "").strip().lower() == "dev"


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
            file_handler = logging.FileHandler(
                filename=os.path.join(_LOG_DIR, "app.log"),
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(fmt)
            root.addHandler(file_handler)

        # ── Reduce noisy third-party libraries ────────────────────────
        noisy_default = os.getenv("LOG_NOISY_LIB_LEVEL", "WARNING").strip().upper()
        noisy_level = getattr(logging, noisy_default, logging.WARNING)
        for noisy in ("sqlalchemy", "werkzeug", "urllib3", "apscheduler"):
            logging.getLogger(noisy).setLevel(noisy_level)

        _LOGGING_CONFIGURED = True
