"""Regional model artifact path resolution utilities."""

from __future__ import annotations

import os
import re
from pathlib import Path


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

    env_key = f"ELECTRICITY_MODEL_PATH_{slug.upper()}"
    env_path = os.getenv(env_key)
    if env_path and Path(env_path).exists():
        return str(Path(env_path))

    regional_candidate = default_path.with_name(
        f"{default_path.stem}_{slug}{default_path.suffix}"
    )
    if regional_candidate.exists():
        return str(regional_candidate)

    if default_path.exists():
        return str(default_path)

    return str(default_path)


def resolve_quantile_pack_path(model_path: str) -> str:
    """Resolve quantile pack path associated with a model artifact path."""

    path = Path(model_path)
    return str(path.with_name(f"{path.stem}_quantiles.pkl"))
