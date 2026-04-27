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
