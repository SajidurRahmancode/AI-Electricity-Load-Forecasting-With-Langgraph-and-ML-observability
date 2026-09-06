"""Bridge between JMA scraper data and electricity model weather features.

Resolves real weather forecast values for the electricity model by:
1. Querying the latest JMAScraperLog row for the target prefecture
2. Falling back to a live JMA scrape when no recent DB row exists
3. Mapping JMA fields (temp_min/max, weather_code, precipitation_prob)
   into the feature names expected by ElectricityModelService._build_row()

The caller can spread the returned dict into predict() kwargs; any key
the caller explicitly provides will still take precedence.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Location → prefecture mapping
# ---------------------------------------------------------------------------

def _match_prefecture(location: str) -> Optional[str]:
    """Map free-text *location* to a PREFECTURE_CONFIGS key.

    Tries exact match (case-insensitive), then substring containment
    in both directions.  Returns None when no match is found.
    """
    from app.backend.services.jma_scraper_service import PREFECTURE_CONFIGS

    raw = (location or "").strip()
    if not raw:
        return None

    strict_mode = os.getenv("JMA_STRICT_LOCATION_MATCH", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }

    # Exact match (case-insensitive)
    lower = raw.lower()

    # Strict mode intentionally avoids generic substring matching to reduce
    # accidental non-Tokyo matches in Tokyo-only deployments.
    if strict_mode:
        if "tokyo" in lower and "Tokyo" in PREFECTURE_CONFIGS:
            return "Tokyo"
        for name in PREFECTURE_CONFIGS:
            if name.lower() == lower:
                return name
        return None

    for name in PREFECTURE_CONFIGS:
        if name.lower() == lower:
            return name

    # Substring match (e.g. "Tokyo, Japan" contains "Tokyo")
    for name in PREFECTURE_CONFIGS:
        if name.lower() in lower or lower in name.lower():
            return name

    return None


# ---------------------------------------------------------------------------
# Weather code → model feature heuristics
# ---------------------------------------------------------------------------

# JMA weather codes:  100-series = sunny,  200-series = cloudy,  300-series = rain
# These heuristics approximate feature values the trained model expects.

def _weather_code_to_features(code: Optional[int]) -> Dict[str, float]:
    """Derive cloud cover, solar irradiance, and rainfall from a JMA weather code.

    Args:
        code: JMA integer code — 100-series sunny, 200-series cloudy,
              300-series rain.

    Returns:
        Dict with keys ``forecast_cloud``, ``forecast_solar``,
        ``forecast_rain`` (empty dict if *code* is None).
    """
    if code is None:
        return {}

    # Default: mild cloudy conditions
    cloud = 5.0
    solar = 4.0
    rain = 2.0

    if 100 <= code < 200:
        # Sunny variants
        cloud = 2.0
        solar = 6.5
        rain = 0.0
        if code in (102,):
            rain = 1.0
            cloud = 3.0
            solar = 5.5
        elif code >= 110:
            # Sunny then cloudy
            cloud = 3.5
            solar = 5.0
    elif 200 <= code < 300:
        # Cloudy variants
        cloud = 6.0
        solar = 3.0
        rain = 0.5
        if code in (202, 203, 214):
            rain = 3.0
            cloud = 7.0
            solar = 2.0
        elif code in (201, 210, 211):
            cloud = 5.0
            solar = 3.5
        elif code in (270, 281):
            cloud = 8.0
            solar = 1.5
            rain = 4.0
    elif 300 <= code < 400:
        # Rainy variants
        cloud = 9.0
        solar = 1.0
        rain = 8.0
        if code == 302:
            rain = 15.0
            cloud = 10.0
            solar = 0.5
        elif code in (301, 313):
            rain = 5.0
            cloud = 8.0
            solar = 1.5

    return {
        "forecast_cloud": cloud,
        "forecast_solar": solar,
        "forecast_rain": rain,
    }


def _estimate_humidity_from_weather(code: Optional[int], temp: Optional[float]) -> float:
    """Estimate relative humidity (%) from weather code and temperature.

    JMA forecasts omit humidity; this heuristic starts from a
    code-based baseline (55–82 %) and adjusts downward for high
    temperatures.  Result is clamped to [30, 95].
    """
    base = 65.0
    if code is not None:
        if 300 <= code < 400:
            base = 82.0
        elif 200 <= code < 300:
            base = 70.0
        elif 100 <= code < 200:
            base = 55.0
    # Warmer temps tend to correlate with slightly lower relative humidity
    if temp is not None and temp > 25:
        base -= min((temp - 25) * 0.8, 10.0)
    return round(max(30.0, min(95.0, base)), 1)


# ---------------------------------------------------------------------------
# JMA day-record → model feature dict
# ---------------------------------------------------------------------------

def _jma_day_to_features(day_record: Dict[str, Any]) -> Dict[str, float]:
    """Convert a single JMA day-level forecast dict to model feature kwargs.

    Derives ``forecast_temp`` (midpoint of min/max), ``forecast_humidity``,
    and weather-code features (cloud, solar, rain).  Precipitation
    probability scales the rain estimate when available.
    """
    features: Dict[str, float] = {}

    temp_min = _safe_float(day_record.get("temp_min"))
    temp_max = _safe_float(day_record.get("temp_max"))

    # Best estimate of "forecast temperature" = midpoint of min/max
    if temp_min is not None and temp_max is not None:
        features["forecast_temp"] = round((temp_min + temp_max) / 2.0, 1)
        features["_temp_min"] = temp_min
        features["_temp_max"] = temp_max
    elif temp_max is not None:
        features["forecast_temp"] = temp_max
        features["_temp_min"] = temp_max - 5.0  # rough fallback spread
        features["_temp_max"] = temp_max
    elif temp_min is not None:
        features["forecast_temp"] = temp_min + 3.0
        features["_temp_min"] = temp_min
        features["_temp_max"] = temp_min + 6.0

    # Weather code → cloud / solar / rain
    code = day_record.get("weather_code")
    code_int = None
    if code is not None:
        try:
            code_int = int(code)
        except (TypeError, ValueError):
            pass
    features.update(_weather_code_to_features(code_int))
    if code_int is not None:
        # Kept raw (not just the derived cloud/solar/rain) so callers that need
        # the Databricks serving schema (weather_code, is_sunny/cloudy/rainy) can use it.
        features["weather_code"] = code_int

    # Precipitation probability → adjust rain estimate
    precip_prob = _safe_float(day_record.get("precipitation_prob"))
    if precip_prob is not None:
        # Scale the rain estimate by actual probability
        if "forecast_rain" in features:
            features["forecast_rain"] = round(
                features["forecast_rain"] * (precip_prob / 50.0), 1
            )
        features["precipitation_prob"] = precip_prob

    # Humidity (JMA doesn't provide this directly)
    features["forecast_humidity"] = _estimate_humidity_from_weather(
        code_int, features.get("forecast_temp")
    )

    return features


# ---------------------------------------------------------------------------
# DB + just-in-time scrape resolver
# ---------------------------------------------------------------------------

def _get_session() -> Optional[Session]:
    try:
        from app.backend.models import SessionLocal
        if SessionLocal is not None:
            return SessionLocal()
    except Exception:
        pass
    return None

def _query_latest_scrape(prefecture: str, max_age: timedelta, db: Optional[Session] = None) -> Optional[Dict[str, Any]]:
    """Read the freshest JMAScraperLog row for *prefecture* within *max_age*.

    Returns the parsed ``forecast_json`` dict, or None if no fresh row
    exists or the app context is unavailable.
    """
    session = db or _get_session()
    if not session:
        return None

    try:
        from app.backend.models import JMAScraperLog

        cutoff = datetime.now() - max_age
        row = (
            session.query(JMAScraperLog)
            .filter(JMAScraperLog.prefecture == prefecture)
            .filter(JMAScraperLog.scraped_at >= cutoff)
            .order_by(JMAScraperLog.scraped_at.desc())
            .first()
        )
        if row and row.forecast_json:
            parsed = json.loads(row.forecast_json)
            if isinstance(parsed, dict):
                return parsed
    except Exception as exc:
        logger.debug("JMA DB query failed for %s: %s", prefecture, exc)
    finally:
        if not db and session:
            session.close()

    return None


def _live_scrape_and_persist(prefecture: str, db: Optional[Session] = None) -> Optional[Dict[str, Any]]:
    """Scrape JMA live for *prefecture* and persist the result to DB.

    Called as the fallback when ``_query_latest_scrape`` finds no
    fresh cached row.  DB persistence is best-effort — a failed
    commit is rolled back silently so the scrape result can still
    be returned.
    """
    try:
        from app.backend.services.jma_scraper_service import get_jma_scraper, PREFECTURE_CONFIGS

        config = PREFECTURE_CONFIGS.get(prefecture)
        if not config:
            return None

        scraper = get_jma_scraper()
        data = scraper.scrape_prefecture(prefecture, config)
        if not data:
            return None

        # Persist so subsequent requests within the staleness window reuse it
        session = db or _get_session()
        if session:
            try:
                from app.backend.models import JMAScraperLog

                scraped_at_str = data.get("scraped_at")
                try:
                    scraped_at_dt = datetime.fromisoformat(scraped_at_str) if scraped_at_str else datetime.now()
                except Exception:
                    scraped_at_dt = datetime.now()

                log_row = JMAScraperLog(
                    prefecture=data.get("prefecture", prefecture),
                    area_code=data.get("area_code"),
                    temp_code=data.get("temp_code"),
                    scraped_at=scraped_at_dt,
                    report_datetime=data.get("report_datetime"),
                    forecast_json=json.dumps(data, ensure_ascii=False),
                )
                session.add(log_row)
                session.commit()
                logger.info("JMA just-in-time scrape persisted for %s", prefecture)
            except Exception as exc:
                try:
                    session.rollback()
                except Exception:
                    pass
                logger.debug("JMA persist failed for %s: %s", prefecture, exc)
            finally:
                if not db and session:
                    session.close()

        return data
    except Exception as exc:
        logger.warning("JMA live scrape failed for %s: %s", prefecture, exc)
        return None


def _find_day_record(forecasts: List[Dict], target_date: datetime) -> Optional[Dict]:
    """Find the forecast record matching *target_date* (YYYY-MM-DD).

    Falls back to the first record in *forecasts* (usually today)
    when no exact date match exists.
    """
    if not forecasts:
        return None

    target_str = target_date.strftime("%Y-%m-%d")

    # Prefer exact date match
    for f in forecasts:
        date_str = str(f.get("date", ""))[:10]
        if date_str == target_str:
            return f

    # Fall back to first available record (usually today)
    return forecasts[0] if forecasts else None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def resolve_jma_weather_features(
    location: str,
    target_date: Optional[datetime] = None,
    max_staleness_hours: float = 2.0,
    db: Optional[Session] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve real JMA weather features for the electricity model.

    Returns a dict of model-ready feature kwargs (forecast_temp, forecast_humidity,
    forecast_cloud, forecast_solar, forecast_rain, forecast_wind) plus metadata
    keys prefixed with ``_`` (e.g. ``_weather_source``, ``_prefecture``).

    Returns ``None`` when no JMA data can be obtained, letting the caller
    fall back to request-provided values or hardcoded defaults.
    """
    logger.debug("resolve_jma_weather_features: location=%s target_date=%s staleness=%.1fh", location, target_date, max_staleness_hours)
    if target_date is None:
        target_date = datetime.now()

    prefecture = _match_prefecture(location)
    if prefecture is None:
        logger.debug("No JMA prefecture match for location=%s", location)
        return None

    max_age = timedelta(hours=max(0.1, float(max_staleness_hours)))
    weather_source = "defaults"

    # 1. Try cached DB row
    jma_data = _query_latest_scrape(prefecture, max_age, db)
    if jma_data is not None:
        weather_source = "jma_cached"
    else:
        # 2. Live scrape + persist
        jma_data = _live_scrape_and_persist(prefecture, db)
        if jma_data is not None:
            weather_source = "jma_live"

    if jma_data is None:
        return None

    forecasts = jma_data.get("forecasts", [])
    if not forecasts:
        return None

    day_record = _find_day_record(forecasts, target_date)
    if day_record is None:
        return None

    features = _jma_day_to_features(day_record)
    if not features:
        return None

    # JMA doesn't provide wind speed directly; keep model default for now
    # but flag the source so callers know
    features["_weather_source"] = weather_source
    features["_prefecture"] = prefecture
    features["_jma_report_datetime"] = jma_data.get("report_datetime")

    logger.debug("JMA features resolved: prefecture=%s source=%s temp=%s", prefecture, weather_source, features.get("forecast_temp"))
    return features


def resolve_jma_daily_forecasts(
    location: str,
    days: int = 7,
    max_staleness_hours: float = 2.0,
    db: Optional[Session] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve per-day JMA forecasts for multi-day electricity prediction.

    Returns a dict with:
      - ``day_features``: list of per-day feature dicts (indexed by day offset)
      - ``_weather_source``: "jma_cached" | "jma_live"
      - ``_prefecture``: matched prefecture name
      - ``fallback_features``: aggregate features to use when per-day lookup misses

    Returns ``None`` when no JMA data can be obtained.
    """
    logger.debug("resolve_jma_daily_forecasts: location=%s days=%d staleness=%.1fh", location, days, max_staleness_hours)
    prefecture = _match_prefecture(location)
    if prefecture is None:
        return None

    max_age = timedelta(hours=max(0.1, float(max_staleness_hours)))
    weather_source = "defaults"

    jma_data = _query_latest_scrape(prefecture, max_age, db)
    if jma_data is not None:
        weather_source = "jma_cached"
    else:
        jma_data = _live_scrape_and_persist(prefecture, db)
        if jma_data is not None:
            weather_source = "jma_live"

    if jma_data is None:
        return None

    forecasts = jma_data.get("forecasts", [])
    if not forecasts:
        return None

    now = datetime.now()
    day_features: List[Optional[Dict[str, float]]] = []

    for day_offset in range(days):
        target = now + timedelta(days=day_offset)
        day_record = _find_day_record(forecasts, target)
        if day_record is not None:
            day_features.append(_jma_day_to_features(day_record))
        else:
            day_features.append(None)

    # Compute aggregate fallback from first available day
    fallback = _jma_day_to_features(forecasts[0]) if forecasts else {}

    return {
        "day_features": day_features,
        "fallback_features": fallback,
        "_weather_source": weather_source,
        "_prefecture": prefecture,
        "_jma_report_datetime": jma_data.get("report_datetime"),
        "_forecast_count": len(forecasts),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any) -> Optional[float]:
    """Coerce *val* to float, returning None for None/empty/NaN/Inf."""
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None
