"""Shared utility functions used across backend modules.

Consolidates helpers that were previously duplicated in routes.py,
routes_forecast.py, routes_electricity.py, app.py, and ml_observability.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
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



