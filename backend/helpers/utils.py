"""Shared utility functions used across backend modules.

Consolidates helpers that were previously duplicated in routes.py,
routes_forecast.py, routes_electricity.py, app.py, and ml_observability.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime
from typing import Any, Optional


def as_float(value: Any) -> Optional[float]:
    """Best-effort numeric coercion; returns None for non-numeric or NaN/Inf."""
    try:
        if value is None:
            return None
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> Optional[int]:
    """Coerce *value* to int, returning None on failure."""
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None

def validate_email(email):
    """Return True if *email* matches a basic RFC-style local@domain pattern."""
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_password(password):
    """Validate password strength: ≥6 chars, at least one letter and one digit.

    Returns:
        tuple[bool, str]: (is_valid, human-readable message).
    """
    import re
    if len(password) < 6:
        return False, "Password must be at least 6 characters long"
    if not re.search(r'[A-Za-z]', password):
        return False, "Password must contain at least one letter"
    if not re.search(r'\d', password):
        return False, "Password must contain at least one number"
    return True, "Valid password"


def as_iso_datetime(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string to a naive datetime, or None on failure."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace('Z', '+00:00')).replace(tzinfo=None)
    except ValueError:
        return None


def is_truthy_env(name: str, default: str = 'false') -> bool:
    """Return True when env var *name* is one of 1/true/yes/on (case-insensitive)."""
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}


def hash_payload(payload: Any) -> str:
    """Return the SHA-256 hex digest of *payload* serialised as sorted JSON."""
    try:
        serialized = json.dumps(payload, sort_keys=True, default=str)
    except Exception:
        serialized = str(payload)
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def get_production_guards() -> dict:
    """Return a dict with all production guard instances.

    Callers pick the subset they need::

        guards = get_production_guards()
        if guards['active']:
            guards['rate_limiter'].check(...)
    """
    import logging
    _logger = logging.getLogger(__name__)

    result: dict[str, Any] = {
        'active': False,
        'observability': None,
        'rate_limiter': None,
        'security_guard': None,
        'pydantic_available': False,
        'ValidationError': Exception,
    }
    try:
        from backend.infrastructure.ml_observability import observability
        from backend.infrastructure.rate_limiter import rate_limiter
        from backend.infrastructure.prompt_security import security_guard
        result.update(
            active=True,
            observability=observability,
            rate_limiter=rate_limiter,
            security_guard=security_guard,
        )
        try:
            from backend.infrastructure.validators import (
                ValidationError,
                PYDANTIC_AVAILABLE,
            )
            result.update(
                pydantic_available=PYDANTIC_AVAILABLE,
                ValidationError=ValidationError,
            )
        except Exception:
            pass
    except Exception as exc:
        _logger.debug("Production guards not loaded: %s", exc)
    return result


def handle_api_errors(logger_instance):
    """Decorator to standardize try/except block, db rollback, and JSON error response."""
    import functools
    from flask import jsonify

    def decorator(f):
        @functools.wraps(f)
        def decorated_function(*args, **kwargs):
            try:
                return f(*args, **kwargs)
            except Exception as exc:
                try:
                    from backend.models import db
                    db.session.rollback()
                except Exception:
                    pass
                logger_instance.error("Error in %s: %s", f.__name__, exc, exc_info=True)
                return jsonify({'success': False, 'message': 'Internal Server Error', 'error': str(exc)}), 500
        return decorated_function
    return decorator
