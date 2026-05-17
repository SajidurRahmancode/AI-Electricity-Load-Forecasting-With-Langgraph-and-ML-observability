"""Shared utility functions used across backend modules.

Consolidates helpers that were previously duplicated in routes.py,
routes_forecast.py, routes_electricity.py, app.py, and ml_observability.py.
"""

from __future__ import annotations

import os
def is_truthy_env(name: str, default: str = 'false') -> bool:
    """Return True when env var *name* is one of 1/true/yes/on (case-insensitive)."""
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}
