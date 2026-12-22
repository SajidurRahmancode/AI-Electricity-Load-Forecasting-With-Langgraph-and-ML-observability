"""Fetch actual electricity demand data from TEPCO open data.

TEPCO publishes previous-day hourly demand CSVs.  For portfolio demo
purposes, when the real URL is unreachable (network, region, or
rate-limit), a synthetic fallback generates realistic diurnal demand
values so the feedback loop keeps running.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import random
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional
from pydantic import ValidationError
from app.backend.models.schemas import TepcoRow

log = logging.getLogger(__name__)

# TEPCO publishes the previous-day demand at this URL.
# The CSV has header rows then "DATE,TIME,実績(万kW)" columns.
TEPCO_CSV_URL = "https://www.tepco.co.jp/forecast/html/images/juyo-dj.csv"

# Realistic demand band for the Tokyo region, already in MW (real TEPCO
# readings after the 万kW→MW conversion range roughly 25,000-40,000 MW).
_MEAN_MW = 28500.0
_AMP_MW = 5000.0  # peak-to-trough half-amplitude


def _generate_synthetic_hourly(target_date: date) -> List[Dict[str, Any]]:
    """Generate 24 synthetic hourly demand values with realistic diurnal shape.

    Uses a cosine curve peaking around 14:00 with random noise.
    """
    rows: List[Dict[str, Any]] = []
    rng = random.Random(target_date.toordinal())  # deterministic per date

    for hour in range(24):
        # Cosine peak at hour 14, trough at hour 2
        factor = math.cos(2 * math.pi * (hour - 14) / 24)
        base = _MEAN_MW + _AMP_MW * factor * 0.5
        noise = rng.gauss(0, 300)
        load_mw = round(max(base + noise, 15000.0), 1)

        rows.append({
            "hour": hour,
            "actual_load_mw": load_mw,
            "source": "synthetic_fallback",
            "date": target_date.isoformat(),
        })

    return rows


def _parse_tepco_csv(raw_text: str, target_date: date) -> List[Dict[str, Any]]:
    """Parse TEPCO juyo CSV text into hourly records with Tolerant Imputation.

    TEPCO CSV format (Shift-JIS encoded):
      Row headers, then lines like:
        2026/4/14,0:00,2800
      The third column is demand in 万kW (10 MW units).
    """
    rows_by_hour: List[Optional[Dict[str, Any]]] = [None] * 24
    # Build date string without zero-padding (cross-platform safe)
    target_str = f"{target_date.year}/{target_date.month}/{target_date.day}"

    reader = csv.reader(io.StringIO(raw_text))
    for line in reader:
        if len(line) < 3:
            continue
        date_cell = line[0].strip()
        if date_cell != target_str:
            continue
        try:
            time_parts = line[1].strip().split(":")
            hour = int(time_parts[0])
            # 万kW → MW: multiply by 10
            demand_mw = float(line[2].strip()) * 10.0
            
            # Pydantic bounds validation
            row_model = TepcoRow(
                hour=hour,
                actual_load_mw=round(demand_mw, 1),
                source="tepco",
                date=target_date.isoformat(),
            )
            rows_by_hour[hour] = row_model.model_dump()
        except (ValueError, IndexError, ValidationError) as e:
            log.debug("TEPCO row validation failed: %s", e)
            continue

    # Tolerant Imputation Strategy
    missing_count = sum(1 for r in rows_by_hour if r is None)
    
    if missing_count > 3:
        log.warning("TEPCO CSV parse failed: %d hours missing/invalid (threshold 3). Rejecting payload.", missing_count)
        return []

    if missing_count > 0:
        log.info("TEPCO CSV missing %d hours. Applying linear interpolation.", missing_count)
        for i in range(24):
            if rows_by_hour[i] is None:
                # Find previous valid
                prev_idx = i - 1
                while prev_idx >= 0 and rows_by_hour[prev_idx] is None:
                    prev_idx -= 1
                # Find next valid
                next_idx = i + 1
                while next_idx < 24 and rows_by_hour[next_idx] is None:
                    next_idx += 1
                
                val_prev = rows_by_hour[prev_idx]['actual_load_mw'] if prev_idx >= 0 else _MEAN_MW
                val_next = rows_by_hour[next_idx]['actual_load_mw'] if next_idx < 24 else val_prev
                
                if prev_idx >= 0 and next_idx < 24:
                    weight = (i - prev_idx) / (next_idx - prev_idx)
                    interp = val_prev + (val_next - val_prev) * weight
                elif prev_idx >= 0:
                    interp = val_prev
                else:
                    interp = val_next
                
                rows_by_hour[i] = {
                    "hour": i,
                    "actual_load_mw": round(interp, 1),
                    "source": "tepco_imputed",
                    "date": target_date.isoformat(),
                }
                
    return [r for r in rows_by_hour if r is not None]


def fetch_tepco_actual_demand(
    target_date: Optional[date] = None,
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """Fetch hourly actual demand for *target_date* (defaults to yesterday).

    Returns::

        {
            "success": True,
            "date": "2026-04-14",
            "source": "tepco" | "synthetic_fallback",
            "records": [ {"hour": 0, "actual_load_mw": 980.0, ...}, ... ],
            "record_count": 24,
        }

    Falls back to synthetic data when the TEPCO URL is unreachable.
    """
    if target_date is None:
        target_date = date.today() - timedelta(days=1)

    log.debug("fetch_tepco_actual_demand: target_date=%s timeout=%.1fs", target_date, timeout_seconds)
    # Try fetching from TEPCO
    try:
        import urllib.request

        req = urllib.request.Request(
            TEPCO_CSV_URL,
            headers={"User-Agent": "ElectricityLoadForecast/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read()
            # TEPCO CSV is typically Shift-JIS encoded
            for encoding in ("shift_jis", "utf-8", "cp932"):
                try:
                    raw_text = raw_bytes.decode(encoding)
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            else:
                raw_text = raw_bytes.decode("utf-8", errors="replace")

        records = _parse_tepco_csv(raw_text, target_date)
        if records:
            log.info(
                "Fetched %d hourly demand records from TEPCO for %s",
                len(records),
                target_date.isoformat(),
            )
            return {
                "success": True,
                "date": target_date.isoformat(),
                "source": "tepco",
                "records": records,
                "record_count": len(records),
            }
        else:
            log.info(
                "TEPCO CSV fetched but no records matched date %s — falling back to synthetic",
                target_date.isoformat(),
            )

    except Exception as exc:
        log.info(
            "TEPCO fetch failed (%s) — falling back to synthetic demand for %s",
            exc,
            target_date.isoformat(),
        )

    # Synthetic fallback
    records = _generate_synthetic_hourly(target_date)
    return {
        "success": True,
        "date": target_date.isoformat(),
        "source": "synthetic_fallback",
        "records": records,
        "record_count": len(records),
    }


def ingest_actual_demand(
    records: List[Dict[str, Any]],
    region: str = "tokyo",
    *,
    db_session: Optional[Any] = None,
    observability: Optional[Any] = None,
) -> Dict[str, Any]:
    """Match fetched demand records against existing forecasts and submit actuals.

    For each hourly record, looks up the corresponding ``LoadForecast`` row
    and calls ``observability.record_actual_load_observation()`` if found.

    Owns the database session only when the caller did not supply one, so the
    scheduled ingestion job no longer leaks a connection per run.
    """
    if db_session is not None:
        return _ingest_actual_demand(
            records, region, db_session=db_session, observability=observability
        )

    from app.backend.models import SessionLocal

    with SessionLocal() as owned_session:
        return _ingest_actual_demand(
            records, region, db_session=owned_session, observability=observability
        )


def _ingest_actual_demand(
    records: List[Dict[str, Any]],
    region: str = "tokyo",
    *,
    db_session: Any = None,
    observability: Optional[Any] = None,
) -> Dict[str, Any]:
    from app.backend.models import LoadForecast
    from ml.models.model_registry import normalize_region_slug

    region_key = normalize_region_slug(region)
    log.info("ingest_actual_demand: region=%s records=%d", region_key, len(records))
    matched = 0
    skipped_no_forecast = 0
    skipped_already_linked = 0
    skipped_synthetic = 0
    errors = 0

    for rec in records:
        hour = rec.get("hour")
        actual_mw = rec.get("actual_load_mw")
        rec_date = rec.get("date")

        if hour is None or actual_mw is None or rec_date is None:
            errors += 1
            continue

        # Synthetic fallback data is not real ground truth — never let it feed
        # drift detection / retrain decisions.
        if rec.get("source") == "synthetic_fallback":
            skipped_synthetic += 1
            continue

        try:
            forecast_dt = datetime.fromisoformat(rec_date).replace(hour=int(hour))
        except (ValueError, TypeError):
            errors += 1
            continue

        # Find matching forecast row
        window_start = forecast_dt - timedelta(minutes=30)
        window_end = forecast_dt + timedelta(minutes=30)

        forecast_row = (
            db_session.query(LoadForecast)
            .filter(
                LoadForecast.location.ilike(f"%{region_key}%"),
                LoadForecast.forecast_datetime >= window_start,
                LoadForecast.forecast_datetime <= window_end,
            )
            .order_by(LoadForecast.forecast_datetime.desc())
            .first()
        )

        if forecast_row is None:
            skipped_no_forecast += 1
            continue



        predicted_mw = float(forecast_row.predicted_load_mw or 0)
        if predicted_mw <= 0:
            skipped_no_forecast += 1
            continue

        # Record in observability
        if observability is not None:
            try:
                observability.record_actual_load_observation(
                    region=region_key,
                    actual_load_mw=float(actual_mw),
                    predicted_load_mw=predicted_mw,
                    forecast_id=forecast_row.id,
                    forecast_datetime=forecast_row.forecast_datetime.isoformat(),
                    horizon_hours=int(forecast_row.horizon_hours or 24),
                    method="auto_tepco_ingestion",
                    features={},
                    degraded_mode=False,
                )
                matched += 1
            except Exception as exc:
                log.warning("Observability record failed for hour %d: %s", hour, exc)
                errors += 1



    log.info("ingest_actual_demand done: matched=%d skipped_no_forecast=%d skipped_linked=%d skipped_synthetic=%d errors=%d",
             matched, skipped_no_forecast, skipped_already_linked, skipped_synthetic, errors)
    return {
        "success": True,
        "region": region_key,
        "total_records": len(records),
        "matched_and_ingested": matched,
        "skipped_no_forecast": skipped_no_forecast,
        "skipped_already_linked": skipped_already_linked,
        "skipped_synthetic": skipped_synthetic,
        "errors": errors,
    }
