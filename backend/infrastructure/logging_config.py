# set up our central application logging here, automatically switching between verbose
# debug output during development and streamlined console warnings for production.

from __future__ import annotations

import logging
import os
import threading

_LOGGING_LOCK = threading.Lock()
_LOGGING_CONFIGURED = False

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
# Log format includes timestamp, log level, logger name, source file and line number, and the message itself.
_FMT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
# Date format for logs: year month day hour minute second
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def _is_dev() -> bool:
    # Checks if our environment is explicitly set to development mode.
    return os.getenv("ENV", "").strip().lower() == "dev"


def configure_logging() -> None:
    # Configures our root loggers safely and idempotently so we never get duplicate log entries.
    global _LOGGING_CONFIGURED
    # We use a lock to ensure that even if multiple threads call configure_logging at 
    # the same time, we only set up logging once.
    with _LOGGING_LOCK:
        if _LOGGING_CONFIGURED:
            return

        dev_mode = _is_dev()
        # means if dev mode is true then set the root level to debug else set it to warning
        root_level = logging.DEBUG if dev_mode else logging.WARNING
        # Create the formatter - this tells the logger EXACTLY how each log line should look
        fmt = logging.Formatter(_FMT, datefmt=_DATE_FMT)

        root = logging.getLogger()
        # Remove any pre-existing handlers to avoid duplicate output
        root.handlers.clear()
        root.setLevel(root_level)

        # ── Console handler (always) 
        console = logging.StreamHandler()
        console.setLevel(root_level)
        console.setFormatter(fmt)
        root.addHandler(console)

        # ── File handler (only in dev), in production we don't need to store logs in a file
        if dev_mode:
            os.makedirs(_LOG_DIR, exist_ok=True)
            file_handler = logging.FileHandler(
                filename=os.path.join(_LOG_DIR, "app.log"),
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(fmt)
            root.addHandler(file_handler)

        #Reduce noisy third-party libraries, this is done to reduce the amount of log messages
        noisy_default = os.getenv("LOG_NOISY_LIB_LEVEL", "WARNING").strip().upper()
        noisy_level = getattr(logging, noisy_default, logging.WARNING)
        for noisy in ("sqlalchemy", "werkzeug", "urllib3", "apscheduler"):
            logging.getLogger(noisy).setLevel(noisy_level)

        _LOGGING_CONFIGURED = True
