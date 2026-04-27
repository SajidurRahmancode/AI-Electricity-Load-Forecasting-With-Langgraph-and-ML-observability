"""Model artifact path resolution utilities."""

from __future__ import annotations

import re


def normalize_region_slug(region: str | None) -> str:
    """Normalize free-text region/location names into a lowercase URL-safe slug.

    Replaces any non-alphanumeric character sequences with ``_`` and strips
    leading/trailing underscores.  Returns ``"default"`` for empty input.

    Args:
        region: Free-text location string (e.g. ``"Tokyo, Japan"``).

    Returns:
        Slug string (e.g. ``"tokyo_japan"``) or ``"default"``.
    """

    raw = (region or "").strip().lower()
    if not raw:
        return "default"
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_") or "default"
