"""ETL pipeline: JMA weather scrapes + TEPCO actual load → training-ready CSV.

Queries the ActualLoadRecord and JMAScraperLog tables, joins by date and
region, and produces a CSV with columns matching what
``backend.feature_engineering.build_features()`` expects — using only Tier A
columns (no Tier C grid-operator volumes).

The output CSV at ``data/real_training_data.csv`` is consumed by the
automated retrain loop via ``RETRAIN_REAL_DATA_PATH``.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.backend.infrastructure.holiday_calendar import is_major_public_holiday_window
from app.backend.infrastructure.jma_weather_features import (
    _jma_day_to_features,
    _match_prefecture,
    _weather_code_to_features,
)

log = logging.getLogger(__name__)

DEFAULT_OUTPUT_PATH = "shared/data/real_training_data.csv"
MIN_ROWS_THRESHOLD = 168  # 1 week of hourly data

_SEASON_FOR_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn"
}

_DOW_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


def _query_actual_load_records(db_session, region: str) -> List[Dict[str, Any]]:
    """Fetch all ActualLoadRecord rows for a region."""
    from app.backend.models.actual_load import ActualLoadRecord
    rows = (
        db_session.query(ActualLoadRecord)
        .filter(ActualLoadRecord.region == region)
        .order_by(ActualLoadRecord.record_date, ActualLoadRecord.hour)
        .all()
    )
    return [r.to_dict() for r in rows]


def _query_jma_scrapes_by_date(db_session, prefecture: str) -> Dict[str, Dict]:
    """Build a date→JMA-features lookup from JMAScraperLog.

    For each calendar date, picks the latest scrape and extracts weather
    features using the existing JMA bridge functions.
    """
    from app.backend.models.scraper import JMAScraperLog

    all_rows = (
        db_session.query(JMAScraperLog)
        .filter(JMAScraperLog.prefecture == prefecture)
        .order_by(JMAScraperLog.scraped_at.desc())
        .all()
    )

    date_features: Dict[str, Dict] = {}
    for row in all_rows:
        try:
            parsed = json.loads(row.forecast_json) if row.forecast_json else {}
        except (json.JSONDecodeError, TypeError):
            continue

        forecasts = parsed.get("forecasts", [])
        for fc in forecasts:
            fc_date_str = str(fc.get("date", ""))[:10]
            if not fc_date_str or fc_date_str in date_features:
                continue
            features = _jma_day_to_features(fc)
            if features:
                date_features[fc_date_str] = features

    return date_features


def _build_row(
    record_date: date,
    hour: int,
    actual_load_mw: float,
    jma_features: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """Assemble one training CSV row from actual-load + JMA weather."""
    dt = datetime(record_date.year, record_date.month, record_date.day, hour)
    dow = dt.weekday()

    weather = jma_features or {}

    return {
        "Datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Real_Used_Volume": actual_load_mw,
        "Forecast_Temperature(°C)": weather.get("forecast_temp", 16.6),
        "Forecast_Humidity(%)": weather.get("forecast_humidity", 64.5),
        "Forecast_Solar(kWh/m²/day)": weather.get("forecast_solar", 4.5),
        "Forecast_WindSpeed(m/s)": weather.get("forecast_wind", 6.0),
        "Forecast_Rainfall(mm)": weather.get("forecast_rain", 4.8),
        "Forecast_CloudCover(0-10)": weather.get("forecast_cloud", 3.3),
        "Day_of_Week": _DOW_NAMES[dow],
        "Is_Holiday": 1 if is_major_public_holiday_window(record_date) else 0,
        "Is_Weekend": 1 if dow >= 5 else 0,
        "Season": _SEASON_FOR_MONTH[dt.month],
        # Columns below are needed by build_features() but will be dropped
        # or ignored by forward-features mode.
        "Plant_Area": "Tokyo",
        "Gen_Capacity(MW)": 200.0,
        "Planned_Outage(MW)": 0.0,
    }


def build_real_training_csv(
    output_path: str = DEFAULT_OUTPUT_PATH,
    region: str = "tokyo",
) -> Dict[str, Any]:
    """Main ETL entrypoint: query DB, join, produce CSV.

    Returns metadata dict with row_count, date_range, and output_path.
    """
    from app.backend.models import SessionLocal

    log.info("ETL: building real training CSV for region=%s", region)

    with SessionLocal() as db_session:
        actual_records = _query_actual_load_records(db_session, region)
        log.info("ETL: found %d actual-load records", len(actual_records))

        if len(actual_records) < MIN_ROWS_THRESHOLD:
            log.warning(
                "ETL: only %d records (need %d) — skipping CSV generation",
                len(actual_records), MIN_ROWS_THRESHOLD,
            )
            return {
                "success": False,
                "reason": "insufficient_data",
                "row_count": len(actual_records),
                "threshold": MIN_ROWS_THRESHOLD,
            }

        prefecture = _match_prefecture(region.title()) or "Tokyo"
        jma_by_date = _query_jma_scrapes_by_date(db_session, prefecture)
        log.info("ETL: found JMA weather features for %d dates", len(jma_by_date))

    rows = []
    jma_hits = 0
    for rec in actual_records:
        rec_date = rec.get("record_date")
        if isinstance(rec_date, str):
            rec_date = date.fromisoformat(rec_date)

        hour = rec.get("hour", 0)
        actual_mw = rec.get("actual_load_mw", 0)

        date_str = rec_date.isoformat() if rec_date else None
        jma_features = jma_by_date.get(date_str)
        if jma_features:
            jma_hits += 1

        rows.append(_build_row(rec_date, hour, actual_mw, jma_features))

    df = pd.DataFrame(rows)
    df = df.sort_values("Datetime").reset_index(drop=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    date_range = f"{df['Datetime'].iloc[0]} to {df['Datetime'].iloc[-1]}"
    log.info(
        "ETL: wrote %d rows to %s (JMA coverage: %d/%d dates)",
        len(df), out, jma_hits, len(actual_records),
    )

    return {
        "success": True,
        "output_path": str(out),
        "row_count": len(df),
        "date_range": date_range,
        "jma_coverage_pct": round(jma_hits / len(actual_records) * 100, 1) if actual_records else 0,
        "region": region,
    }
