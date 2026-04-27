"""Diurnal correction post-processor for electricity load predictions.

The trained model predicts a near-constant ~1100 MW because:
  1. BELNDER_Forecast_Volume dominates (63-85% importance) and is constant at inference
  2. The synthetic training CSV has no real diurnal shape

This module applies a lightweight multiplier curve AFTER the model predicts,
injecting realistic time-of-day variation without retraining.

Profile JSON format (data/diurnal_profile.json):
  {
    "base_profile":      {"0": 0.90, ..., "23": 0.93},
    "seasonal_profiles": {"Summer": {"0": 0.87, ...}, ...}
  }
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

_DEFAULT_PROFILE_PATH = "data/diurnal_profile.json"

# Module-level cache — loaded once per process
_cached_profile: Optional[dict] = None
_cached_path: Optional[str] = None


def load_diurnal_profile(profile_path: Optional[str] = None) -> Optional[dict]:
    """Load diurnal profile JSON from disk (cached after first load).

    Args:
        profile_path: Path to JSON file. Defaults to ``data/diurnal_profile.json``.

    Returns:
        Parsed profile dict with ``base_profile`` and ``seasonal_profiles``
        keys, or ``None`` if the file is missing or unparseable.
    """
    global _cached_profile, _cached_path

    if profile_path is None:
        profile_path = _DEFAULT_PROFILE_PATH

    if _cached_profile is not None and _cached_path == profile_path:
        return _cached_profile

    path = Path(profile_path)
    if not path.exists():
        log.info("Diurnal profile not found at %s — correction disabled", profile_path)
        return None

    try:
        with open(path) as f:
            profile = json.load(f)
        _cached_profile = profile
        _cached_path = profile_path
        log.info("Loaded diurnal profile from %s (version=%s)", profile_path, profile.get("version"))
        return profile
    except Exception as exc:
        log.warning("Failed to load diurnal profile %s: %s", profile_path, exc)
        return None


def get_diurnal_factor(hour: int, season: Optional[str] = None, profile: Optional[dict] = None) -> float:
    """Return the diurnal multiplier for a given hour and optional season.

    Returns 1.0 (no correction) if the profile is unavailable.
    """
    if profile is None:
        profile = load_diurnal_profile()
    if profile is None:
        return 1.0

    hour_key = str(int(hour) % 24)

    # Prefer seasonal profile, fall back to base
    if season and "seasonal_profiles" in profile:
        seasonal = profile["seasonal_profiles"].get(season)
        if seasonal and hour_key in seasonal:
            return float(seasonal[hour_key])

    base = profile.get("base_profile", {})
    if hour_key in base:
        return float(base[hour_key])

    return 1.0


def apply_diurnal_correction(prediction: float, hour: int, season: Optional[str] = None) -> float:
    """Apply diurnal correction to a raw model prediction.

    prediction * diurnal_factor[hour, season]

    If the profile is not available, returns the prediction unchanged.
    """
    factor = get_diurnal_factor(hour, season)
    return prediction * factor


def reset_cache() -> None:
    """Clear the cached profile (useful for testing)."""
    global _cached_profile, _cached_path
    _cached_profile = None
    _cached_path = None
