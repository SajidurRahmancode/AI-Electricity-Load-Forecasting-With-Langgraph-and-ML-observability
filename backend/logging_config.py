"""Centralized logging configuration for app/runtime modules."""

from __future__ import annotations

import logging
import os
import threading

_LOGGING_LOCK = threading.Lock()
_LOGGING_CONFIGURED = False


def configure_logging() -> None:
    """Configure root logging once in an idempotent way."""
    global _LOGGING_CONFIGURED

    with _LOGGING_LOCK:
        if _LOGGING_CONFIGURED:
            return

        level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
        level = getattr(logging, level_name, logging.INFO)
        fmt = os.getenv("LOG_FORMAT", "%(asctime)s [%(levelname)s] %(name)s: %(message)s")

        root = logging.getLogger()
        if not root.handlers:
            logging.basicConfig(level=level, format=fmt)
        else:
            root.setLevel(level)
            for handler in root.handlers:
                if handler.formatter is None:
                    handler.setFormatter(logging.Formatter(fmt))

        # Reduce noisy libraries in local/test loops unless user explicitly overrides.
        noisy_default = os.getenv("LOG_NOISY_LIB_LEVEL", "WARNING").strip().upper()
        noisy_level = getattr(logging, noisy_default, logging.WARNING)
        for noisy in ("sqlalchemy", "engineio", "socketio", "werkzeug"):
            logging.getLogger(noisy).setLevel(noisy_level)

        _LOGGING_CONFIGURED = True
