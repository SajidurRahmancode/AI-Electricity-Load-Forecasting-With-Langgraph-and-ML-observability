"""Load-lag resolution: DB history lookup, rolling stats, and fallback defaults."""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.ml.electricity_feature_rows import DEFAULTS as _DEFAULTS
from backend.ml.model_registry import normalize_region_slug

log = logging.getLogger(__name__)

LAG_SPECS = [
    ("Real_Used_Volume_Lag_1H", "real_used_volume_lag_1h", 1),
    ("Real_Used_Volume_Lag_2H", "real_used_volume_lag_2h", 2),
    ("Real_Used_Volume_Lag_4H", "real_used_volume_lag_4h", 4),
    ("Real_Used_Volume_Lag_12H", "real_used_volume_lag_12h", 12),
    ("Real_Used_Volume_Lag_24H", "real_used_volume_lag_24h", 24),
    ("Real_Used_Volume_Lag_48H", "real_used_volume_lag_48h", 48),
    ("Real_Used_Volume_Lag_7D", "real_used_volume_lag_7d", 168),
]


def query_recent_actual_loads(
    location: str,
    as_of: datetime,
    lookback_hours: int = 24 * 9,
) -> List[Tuple[datetime, float]]:
    """Read recent actual-load history for lag hydration in online inference."""
    log.log(5, "⚡ query_recent_actual_loads location=%s as_of=%s lookback=%dh", location, as_of, lookback_hours)
    try:
        from sqlalchemy import func
        from backend.models import ForecastActualLoadLink

        region = normalize_region_slug(location)
        window_start = as_of - timedelta(hours=lookback_hours)

        rows = (
            ForecastActualLoadLink.query
            .filter(func.lower(ForecastActualLoadLink.region) == region)
            .filter(ForecastActualLoadLink.forecast_datetime <= as_of)
            .filter(ForecastActualLoadLink.forecast_datetime >= window_start)
            .order_by(ForecastActualLoadLink.forecast_datetime.asc())
            .all()
        )

        hydrated = [
            (row.forecast_datetime, float(row.actual_load_mw))
            for row in rows
            if row.forecast_datetime is not None and row.actual_load_mw is not None
        ]

        if hydrated:
            log.log(5, "⚡ Lag hydration: %d actual-load records found for %s", len(hydrated), region)
            return hydrated

        legacy_rows = (
            ForecastActualLoadLink.query
            .filter(ForecastActualLoadLink.forecast_datetime <= as_of)
            .filter(ForecastActualLoadLink.forecast_datetime >= window_start)
            .order_by(ForecastActualLoadLink.forecast_datetime.asc())
            .all()
        )
        hydrated = [
            (row.forecast_datetime, float(row.actual_load_mw))
            for row in legacy_rows
            if row.forecast_datetime is not None
            and row.actual_load_mw is not None
            and normalize_region_slug(getattr(row, "region", None)) == region
        ]
        if hydrated:
            log.log(5, "⚡ Lag hydration: %d legacy actual-load records for %s", len(hydrated), region)
            return hydrated

        from backend.models import LoadForecast

        ledger_rows = (
            LoadForecast.query
            .filter(LoadForecast.forecast_datetime <= as_of)
            .filter(LoadForecast.forecast_datetime >= window_start)
            .order_by(LoadForecast.forecast_datetime.asc())
            .all()
        )
        log.log(5, "⚡ Lag hydration: using %d ledger surrogates for %s", len(ledger_rows), region)
        return [
            (row.forecast_datetime, float(row.predicted_load_mw))
            for row in ledger_rows
            if row.forecast_datetime is not None
            and row.predicted_load_mw is not None
            and normalize_region_slug(getattr(row, "location", None)) == region
        ]
    except Exception as exc:
        log.warning("⚡ Failed to query recent actual load history for lag hydration: %s", exc)
        return []


def resolve_load_lag_values(
    location: str,
    dt: datetime,
    kwargs: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Resolve load lag and rolling features from request override, DB history, or safe defaults."""

    base_default = float(kwargs.get("belnder_forecast", _DEFAULTS["belnder_forecast"]))
    series = query_recent_actual_loads(location=location, as_of=dt)
    tolerance_seconds = 2 * 60 * 60

    resolved: Dict[str, float] = {}
    degraded_reasons: List[str] = []

    has_any_bootstrap = any(
        kwargs.get(kn) is not None for _, kn, _ in LAG_SPECS
    )

    for feature_name, kwarg_name, lag_hours in LAG_SPECS:
        explicit = kwargs.get(kwarg_name)
        if explicit is not None:
            try:
                resolved[feature_name] = float(explicit)
                continue
            except (TypeError, ValueError):
                pass

        lag_target = dt - timedelta(hours=lag_hours)
        chosen = None
        if series:
            nearest_dt, nearest_val = min(
                series,
                key=lambda item: abs((item[0] - lag_target).total_seconds()),
            )
            if abs((nearest_dt - lag_target).total_seconds()) <= tolerance_seconds:
                chosen = float(nearest_val)

        if chosen is None and series:
            nearest_dt, nearest_val = min(
                series,
                key=lambda item: abs((item[0] - lag_target).total_seconds()),
            )
            chosen = float(nearest_val)

        if chosen is None:
            chosen = base_default
            if not has_any_bootstrap:
                degraded_reasons.append(f"load_lag_history_unavailable_{lag_hours}h")

        resolved[feature_name] = float(chosen)

    recent_4h = [val for ts, val in series if ts > (dt - timedelta(hours=4)) and ts <= dt]
    recent_24h = [val for ts, val in series if ts > (dt - timedelta(hours=24)) and ts <= dt]

    explicit_lag_count = sum(
        1 for _, kwarg_name, _ in LAG_SPECS
        if kwargs.get(kwarg_name) is not None
    )
    has_bootstrap = explicit_lag_count > 0 and not series

    if recent_4h:
        resolved["Real_Used_Volume_RollingMean_4H"] = float(np.mean(recent_4h))
    elif has_bootstrap:
        vals_4h = [resolved[k] for k in ("Real_Used_Volume_Lag_1H", "Real_Used_Volume_Lag_2H", "Real_Used_Volume_Lag_4H") if k in resolved]
        resolved["Real_Used_Volume_RollingMean_4H"] = float(np.mean(vals_4h)) if vals_4h else float(resolved["Real_Used_Volume_Lag_1H"])
    else:
        resolved["Real_Used_Volume_RollingMean_4H"] = float(resolved["Real_Used_Volume_Lag_1H"])

    if recent_24h:
        resolved["Real_Used_Volume_RollingMean_24H"] = float(np.mean(recent_24h))
        resolved["Real_Used_Volume_RollingStd_24H"] = float(np.std(recent_24h))
        resolved["Real_Used_Volume_RollingMax_24H"] = float(np.max(recent_24h))
    elif has_bootstrap:
        all_lag_vals = [resolved[fn] for fn, _, _ in LAG_SPECS if fn in resolved]
        resolved["Real_Used_Volume_RollingMean_24H"] = float(np.mean(all_lag_vals)) if all_lag_vals else float(resolved["Real_Used_Volume_Lag_24H"])
        resolved["Real_Used_Volume_RollingStd_24H"] = float(np.std(all_lag_vals)) if len(all_lag_vals) > 1 else 0.0
        resolved["Real_Used_Volume_RollingMax_24H"] = float(np.max(all_lag_vals)) if all_lag_vals else float(resolved["Real_Used_Volume_Lag_24H"])
    else:
        resolved["Real_Used_Volume_RollingMean_24H"] = float(resolved["Real_Used_Volume_Lag_24H"])
        resolved["Real_Used_Volume_RollingStd_24H"] = 0.0
        resolved["Real_Used_Volume_RollingMax_24H"] = float(resolved["Real_Used_Volume_Lag_24H"])
        degraded_reasons.append("load_rolling_history_unavailable")

    if degraded_reasons:
        log.log(5, "⚡ Lag resolution degraded for %s: %s", location, sorted(set(degraded_reasons)))
    return resolved, sorted(set(degraded_reasons))
