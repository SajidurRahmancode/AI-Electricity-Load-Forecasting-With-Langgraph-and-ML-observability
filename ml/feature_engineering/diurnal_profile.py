"""Diurnal profile loader with lightweight cache.

Compatibility module retained for tests and legacy imports.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

# Resolve against the repo root rather than the process CWD, which varies
# between the API, the worker and the Databricks notebooks.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PROFILE_PATH = _REPO_ROOT / "shared" / "config" / "diurnal_profile.json"
_PROFILE_CACHE: Optional[Dict[str, Any]] = None


def reset_cache() -> None:
    """Clear the in-memory diurnal profile cache."""
    global _PROFILE_CACHE
    _PROFILE_CACHE = None


def load_profile(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and cache the diurnal profile JSON if it exists."""
    global _PROFILE_CACHE

    if _PROFILE_CACHE is not None:
        return _PROFILE_CACHE

    profile_path = Path(path or _DEFAULT_PROFILE_PATH)
    if not profile_path.exists():
        _PROFILE_CACHE = {}
        return _PROFILE_CACHE

    try:
        _PROFILE_CACHE = json.loads(profile_path.read_text(encoding="utf-8"))
        return _PROFILE_CACHE
    except Exception as exc:
        log.warning("Failed to load diurnal profile from %s: %s", profile_path, exc)
        _PROFILE_CACHE = {}
        return _PROFILE_CACHE


def multiplier(hour: int, season: Optional[str] = None) -> float:
    """Return hour-level multiplier from profile; default to 1.0 when unavailable."""
    profile = load_profile()
    base = profile.get("base_profile") or {}
    seasonal = profile.get("seasonal_profiles") or {}

    key = str(int(hour) % 24)
    if season:
        season_table = seasonal.get(str(season)) or {}
        if key in season_table:
            try:
                return float(season_table[key])
            except (TypeError, ValueError):
                return 1.0

    if key in base:
        try:
            return float(base[key])
        except (TypeError, ValueError):
            return 1.0

    return 1.0
