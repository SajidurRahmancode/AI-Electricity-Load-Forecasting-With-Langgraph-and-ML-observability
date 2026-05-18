# We manage model artifact path resolution and location string formatting here.

from __future__ import annotations

import re


def normalize_region_slug(region: str | None) -> str:
    # Converts messy region strings into clean, lowercase slugs suitable for filenames or database keys.

    raw = (region or "").strip().lower()
    if not raw:
        return "default"
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_") or "default"
