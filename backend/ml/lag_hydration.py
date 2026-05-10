"""Lag hydration helpers for electricity inference.

This module populates lag/rolling load features from recent history.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from backend.ml.electricity_feature_rows import DEFAULTS

log = logging.getLogger(__name__)


_LAG_HOURS_RE = re.compile(r"^Real_Used_Volume_Lag_(\d+)H$")
_LAG_DAYS_RE = re.compile(r"^Real_Used_Volume_Lag_(\d+)D$")
_ROLLING_MEAN_RE = re.compile(r"^Real_Used_Volume_RollingMean_(\d+)H$")
_ROLLING_STD_RE = re.compile(r"^Real_Used_Volume_RollingStd_(\d+)H$")


def query_recent_actual_loads(*, location: str, anchor_dt: datetime, lookback_hours: int) -> List[Tuple[datetime, float]]:
    """Query recent historical actual loads.

    Default implementation is intentionally conservative and context-free.
    It returns an empty list outside an attached data source; tests monkeypatch
    this function to inject deterministic history.
    """
    _ = (location, anchor_dt, lookback_hours)
    return []


def _default_load(kwargs: Dict[str, object]) -> float:
    try:
        return float(kwargs.get("belnder_forecast", DEFAULTS["belnder_forecast"]))
    except (TypeError, ValueError):
        return float(DEFAULTS["belnder_forecast"])


def _to_sorted_series(history: Sequence[Tuple[datetime, float]], anchor_dt: datetime) -> List[float]:
    filtered: List[Tuple[datetime, float]] = []
    for ts, value in history:
        try:
            ts_dt = pd.to_datetime(ts).to_pydatetime()
            if ts_dt < anchor_dt:
                filtered.append((ts_dt, float(value)))
        except Exception:
            continue

    filtered.sort(key=lambda pair: pair[0])
    return [value for _, value in filtered]


def hydrate_load_lag_features(*, feature_names: Iterable[str], kwargs: Dict[str, object]) -> Tuple[Dict[str, object], List[str]]:
    """Inject lag/rolling kwargs needed by the current model feature contract."""
    feature_names = list(feature_names or [])

    required_lag_hours: List[int] = []
    required_lag_days: List[int] = []
    required_mean_windows: List[int] = []
    required_std_windows: List[int] = []

    for name in feature_names:
        if m := _LAG_HOURS_RE.match(name):
            required_lag_hours.append(int(m.group(1)))
        elif m := _LAG_DAYS_RE.match(name):
            required_lag_days.append(int(m.group(1)))
        elif m := _ROLLING_MEAN_RE.match(name):
            required_mean_windows.append(int(m.group(1)))
        elif m := _ROLLING_STD_RE.match(name):
            required_std_windows.append(int(m.group(1)))

    if not (required_lag_hours or required_lag_days or required_mean_windows or required_std_windows):
        return kwargs, []

    hydrated = dict(kwargs)
    reasons: List[str] = []

    dt_str = hydrated.get("datetime_str") or datetime.now().isoformat()
    anchor_dt = pd.to_datetime(dt_str).to_pydatetime()
    location = str(hydrated.get("location") or "Tokyo")

    max_required_hours = 0
    if required_lag_hours:
        max_required_hours = max(max_required_hours, max(required_lag_hours))
    if required_lag_days:
        max_required_hours = max(max_required_hours, max(required_lag_days) * 24)
    if required_mean_windows:
        max_required_hours = max(max_required_hours, max(required_mean_windows))
    if required_std_windows:
        max_required_hours = max(max_required_hours, max(required_std_windows))

    history = query_recent_actual_loads(
        location=location,
        anchor_dt=anchor_dt,
        lookback_hours=max_required_hours + 2,
    )
    values = _to_sorted_series(history, anchor_dt)

    fallback = _default_load(hydrated)

    if not values:
        for hours in sorted(set(required_lag_hours)):
            hydrated[f"real_used_volume_lag_{hours}h"] = fallback
            reasons.append(f"load_lag_history_unavailable_{hours}h")
        for days in sorted(set(required_lag_days)):
            hydrated[f"real_used_volume_lag_{days}d"] = fallback
            reasons.append(f"load_lag_history_unavailable_{days}d")
        for window in sorted(set(required_mean_windows)):
            hydrated[f"real_used_volume_rollingmean_{window}h"] = fallback
            reasons.append(f"load_lag_history_unavailable_rollingmean_{window}h")
        for window in sorted(set(required_std_windows)):
            hydrated[f"real_used_volume_rollingstd_{window}h"] = 0.0
            reasons.append(f"load_lag_history_unavailable_rollingstd_{window}h")
        return hydrated, sorted(set(reasons))

    for hours in sorted(set(required_lag_hours)):
        idx = min(hours, len(values))
        hydrated[f"real_used_volume_lag_{hours}h"] = float(values[-idx])

    for days in sorted(set(required_lag_days)):
        hours = days * 24
        idx = min(hours, len(values))
        hydrated[f"real_used_volume_lag_{days}d"] = float(values[-idx])

    for window in sorted(set(required_mean_windows)):
        n = min(window, len(values))
        segment = values[-n:]
        hydrated[f"real_used_volume_rollingmean_{window}h"] = float(sum(segment) / len(segment))

    for window in sorted(set(required_std_windows)):
        n = min(window, len(values))
        segment = values[-n:]
        if len(segment) < 2:
            hydrated[f"real_used_volume_rollingstd_{window}h"] = 0.0
            continue
        mean = sum(segment) / len(segment)
        var = sum((x - mean) ** 2 for x in segment) / (len(segment) - 1)
        hydrated[f"real_used_volume_rollingstd_{window}h"] = float(var ** 0.5)

    return hydrated, []
