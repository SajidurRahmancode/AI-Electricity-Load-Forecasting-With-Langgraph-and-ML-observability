"""Regional model artifact path resolution utilities."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

log = logging.getLogger(__name__)

# Below-DEBUG level for per-slot hot-loop messages that repeat 72+ times per request
_TRACE = 5


def normalize_region_slug(region: str | None) -> str:
    """Normalize free-text region/location names into a safe slug."""

    raw = (region or "").strip().lower()
    if not raw:
        return "default"
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_") or "default"


def resolve_regional_model_path(default_model_path: str, region: str | None) -> str:
    """Resolve best model path for a region, falling back to default artifact."""

    default_path = Path(default_model_path)
    slug = normalize_region_slug(region)
    log.log(_TRACE, "resolve_regional_model_path: region=%r slug=%s default=%s", region, slug, default_model_path)

    env_key = f"ELECTRICITY_MODEL_PATH_{slug.upper()}"
    env_path = os.getenv(env_key)
    if env_path and Path(env_path).exists():
        log.info("Using env-override model path: %s=%s", env_key, env_path)
        return str(Path(env_path))

    regional_candidate = default_path.with_name(
        f"{default_path.stem}_{slug}{default_path.suffix}"
    )
    if regional_candidate.exists():
        log.info("Using regional model artifact: %s", regional_candidate)
        return str(regional_candidate)

    log.log(_TRACE, "Falling back to default model path: %s", default_model_path)
    return default_model_path


def resolve_horizon_model_path(default_model_path: str, horizon_hours: int) -> str:
    """Resolve best model artifact for a prediction horizon.

    Horizon buckets:
        short  (1-12h)  — bootstrap lags reliable
        medium (12-48h) — partial lag availability
        long   (48h+)   — calendar + weather only

    Falls back to ``default_model_path`` when no horizon-specific artifact exists.
    """
    if horizon_hours <= 12:
        bucket = "short"
    elif horizon_hours <= 48:
        bucket = "medium"
    else:
        bucket = "long"

    path = Path(default_model_path)
    candidate = path.with_name(f"{path.stem}_{bucket}{path.suffix}")
    if candidate.exists():
        log.debug("Horizon model resolved: bucket=%s path=%s", bucket, candidate)
        return str(candidate)
    log.log(_TRACE, "No horizon-specific model for bucket=%s, using default", bucket)
    return default_model_path


def resolve_quantile_pack_path(model_path: str) -> str:
    """Resolve quantile pack path associated with a model artifact path."""

    path = Path(model_path)
    return str(path.with_name(f"{path.stem}_quantiles.pkl"))
