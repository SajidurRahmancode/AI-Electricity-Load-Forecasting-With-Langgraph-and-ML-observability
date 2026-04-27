"""Bulk-import historical TEPCO hourly demand from CSV files.

Reads all ``data/tepco_raw/*.csv`` files (Shift-JIS daily demand CSVs),
converts units (万kW → MW), enriches with real hourly weather from
Open-Meteo's Historical Weather API, and writes a training-ready CSV to
``data/real_training_data.csv`` that the retrain pipeline consumes via
``RETRAIN_REAL_DATA_PATH``.

Usage::

    python -m backend.ml.import_tepco_historical
    python -m backend.ml.import_tepco_historical --no-weather       # skip API, use monthly averages
    python -m backend.ml.import_tepco_historical --weather-cache-only  # use cached weather, no API
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import urllib.request
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

DEFAULT_INPUT_DIR = "data/tepco_raw"
DEFAULT_OUTPUT_PATH = "data/real_training_data.csv"

_DOW_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

from backend.ml.electricity_feature_rows import SEASON_FOR_MONTH as _SEASON_FOR_MONTH

# Tokyo monthly climatological averages (JMA 1991-2020 normals).
# Used as fallback weather values when Open-Meteo data is unavailable.
_TOKYO_MONTHLY_WEATHER: Dict[int, Dict[str, float]] = {
    1:  {"temp": 5.2,  "humidity": 52, "solar": 3.2, "wind": 3.4, "rain": 1.7, "cloud": 3.8},
    2:  {"temp": 5.7,  "humidity": 53, "solar": 3.5, "wind": 3.5, "rain": 1.8, "cloud": 4.2},
    3:  {"temp": 8.7,  "humidity": 56, "solar": 4.0, "wind": 3.8, "rain": 3.5, "cloud": 5.0},
    4:  {"temp": 13.9, "humidity": 62, "solar": 4.5, "wind": 3.5, "rain": 4.2, "cloud": 5.5},
    5:  {"temp": 18.2, "humidity": 68, "solar": 5.0, "wind": 3.2, "rain": 4.5, "cloud": 5.8},
    6:  {"temp": 21.4, "humidity": 75, "solar": 4.0, "wind": 2.8, "rain": 6.5, "cloud": 7.0},
    7:  {"temp": 25.0, "humidity": 77, "solar": 4.5, "wind": 2.9, "rain": 5.2, "cloud": 6.5},
    8:  {"temp": 26.4, "humidity": 73, "solar": 5.0, "wind": 2.8, "rain": 4.0, "cloud": 5.5},
    9:  {"temp": 22.8, "humidity": 69, "solar": 3.8, "wind": 2.7, "rain": 6.2, "cloud": 6.2},
    10: {"temp": 17.5, "humidity": 65, "solar": 3.5, "wind": 2.8, "rain": 5.5, "cloud": 5.5},
    11: {"temp": 12.1, "humidity": 60, "solar": 3.2, "wind": 2.9, "rain": 2.8, "cloud": 4.5},
    12: {"temp": 7.6,  "humidity": 56, "solar": 3.0, "wind": 3.2, "rain": 1.8, "cloud": 3.8},
}

# Approximate Japanese public holiday (month, day) ranges — no external deps.
# Each entry is ((start_month, start_day), (end_month, end_day)).
_HOLIDAY_WINDOWS = [
    ((1, 1), (1, 3)),     # New Year
    ((2, 11), (2, 11)),   # National Foundation Day
    ((2, 23), (2, 23)),   # Emperor's Birthday
    ((3, 21), (3, 21)),   # Vernal Equinox
    ((4, 29), (4, 29)),   # Showa Day
    ((5, 3), (5, 5)),     # Golden Week
    ((7, 19), (7, 19)),   # Marine Day (approx 3rd Monday)
    ((8, 11), (8, 11)),   # Mountain Day
    ((9, 19), (9, 19)),   # Respect for Aged (approx 3rd Monday)
    ((9, 23), (9, 23)),   # Autumnal Equinox
    ((10, 10), (10, 10)), # Sports Day (approx 2nd Monday)
    ((11, 3), (11, 3)),   # Culture Day
    ((11, 23), (11, 23)), # Labor Thanksgiving
    ((12, 29), (12, 31)), # Year-end
    ((8, 13), (8, 16)),   # Obon
]


def _is_holiday(d: date) -> int:
    """Return 1 if *d* falls within any ``_HOLIDAY_WINDOWS`` range, else 0."""
    for (sm, sd), (em, ed) in _HOLIDAY_WINDOWS:
        try:
            start = date(d.year, sm, sd)
            end = date(d.year, em, ed)
            if start <= d <= end:
                return 1
        except ValueError:
            continue
    return 0


_OPEN_METEO_BASE = "https://archive-api.open-meteo.com/v1/archive"
_OPEN_METEO_PARAMS = (
    "hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,"
    "precipitation,cloud_cover,shortwave_radiation"
    "&latitude=35.6762&longitude=139.6503&timezone=Asia/Tokyo"
)
_WEATHER_CACHE_DIR = "data/open_meteo_cache"

_YEARLY_CHUNKS = [
    ("2022-04-01", "2023-03-31"),
    ("2023-04-01", "2024-03-31"),
    ("2024-04-01", "2025-03-31"),
    ("2025-04-01", "2025-12-31"),
    ("2026-01-01", "2026-04-18"),
]


def _fetch_open_meteo_chunk(start: str, end: str, cache_dir: Path) -> Optional[dict]:
    """Fetch one date range from the Open-Meteo Historical Weather API.

    Results are cached as JSON files in *cache_dir* so repeated runs
    skip the network call.

    Args:
        start: ISO date string (``"YYYY-MM-DD"``).
        end: ISO date string (``"YYYY-MM-DD"``).
        cache_dir: Directory to read/write cache files.

    Returns:
        Parsed API response dict with ``hourly`` key, or ``None`` on failure.
    """
    cache_file = cache_dir / f"weather_{start}_{end}.json"
    if cache_file.exists():
        log.info("  Cache hit: %s", cache_file.name)
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)

    url = f"{_OPEN_METEO_BASE}?{_OPEN_METEO_PARAMS}&start_date={start}&end_date={end}"
    log.info("  Fetching %s to %s from Open-Meteo...", start, end)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TEPCO-Import/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "hourly" not in data:
            log.warning("  Unexpected response (no hourly key): %s", list(data.keys()))
            return None
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f)
        hours = len(data["hourly"]["time"])
        log.info("  Got %d hourly records, cached to %s", hours, cache_file.name)
        return data
    except Exception as exc:
        log.warning("  Open-Meteo fetch failed (%s → %s): %s", start, end, exc)
        return None


def _build_weather_lookup(cache_dir: Path, fetch: bool = True) -> Dict[str, Dict[str, float]]:
    """Build datetime→weather dict from Open-Meteo data.

    Iterates over yearly chunks, fetches or reads cached data, and converts
    units (shortwave W/m² → daily kWh/m², wind km/h → m/s, cloud % → 0-10).

    Args:
        cache_dir: Directory for per-chunk JSON cache files.
        fetch: If ``True``, call the API for missing chunks.  If ``False``,
            only read already-cached files.

    Returns:
        Dict keyed by ``"YYYY-MM-DD HH:00:00"`` with sub-dicts containing
        ``temp``, ``humidity``, ``wind``, ``rain``, ``cloud``, ``solar``.
    """
    cache_path = Path(cache_dir)
    lookup: Dict[str, Dict[str, float]] = {}

    # Pre-compute daily solar totals: date_str → sum of hourly W/m²
    daily_solar_wh: Dict[str, float] = {}
    all_hourly: List[tuple] = []

    for start, end in _YEARLY_CHUNKS:
        if fetch:
            data = _fetch_open_meteo_chunk(start, end, cache_path)
        else:
            cache_file = cache_path / f"weather_{start}_{end}.json"
            if cache_file.exists():
                with open(cache_file, encoding="utf-8") as f:
                    data = json.load(f)
            else:
                continue

        if not data or "hourly" not in data:
            continue

        h = data["hourly"]
        times = h.get("time", [])
        for i, t in enumerate(times):
            date_str = t[:10]
            sw = h.get("shortwave_radiation", [None] * len(times))[i]
            if sw is not None:
                daily_solar_wh[date_str] = daily_solar_wh.get(date_str, 0.0) + sw

            all_hourly.append((i, t, data))

    for i, t, data in all_hourly:
        h = data["hourly"]
        dt_str = t.replace("T", " ") + ":00"

        temp = h.get("temperature_2m", [None])[i]
        humidity = h.get("relative_humidity_2m", [None])[i]
        wind_kmh = h.get("wind_speed_10m", [None])[i]
        precip = h.get("precipitation", [None])[i]
        cloud_pct = h.get("cloud_cover", [None])[i]

        date_str = t[:10]
        solar_kwh = round(daily_solar_wh.get(date_str, 0.0) / 1000.0, 2)

        if temp is not None:
            lookup[dt_str] = {
                "temp": round(temp, 1),
                "humidity": round(humidity, 1) if humidity is not None else None,
                "wind": round(wind_kmh / 3.6, 1) if wind_kmh is not None else None,
                "rain": round(precip, 1) if precip is not None else None,
                "cloud": round(cloud_pct / 10.0, 1) if cloud_pct is not None else None,
                "solar": solar_kwh,
            }

    log.info("Weather lookup built: %d hourly entries", len(lookup))
    return lookup


def _parse_daily_csv(
    raw_bytes: bytes,
    filename: str,
    weather_lookup: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    """Parse a single TEPCO daily demand CSV from raw bytes.

    Handles Shift-JIS/CP932/UTF-8 encoding detection.  Converts demand
    units from 万kW (×10 000 kW) to MW (×10) and enriches each row with
    real or fallback weather values, day-of-week, holiday, and season.

    Args:
        raw_bytes: Raw file content.
        filename: Original filename (for logging).
        weather_lookup: Optional datetime→weather dict from Open-Meteo.

    Returns:
        List of row dicts ready for CSV writing.
    """
    for encoding in ("shift_jis", "cp932", "utf-8"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    rows: List[Dict[str, Any]] = []
    in_data_section = False

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("DATE,TIME"):
            in_data_section = True
            continue

        if not in_data_section:
            continue

        parts = stripped.split(",")
        if len(parts) < 4:
            continue

        try:
            date_str = parts[0].strip()
            time_str = parts[1].strip()
            actual_str = parts[2].strip()
            forecast_str = parts[3].strip() if len(parts) > 3 else ""
            utilization_str = parts[4].strip() if len(parts) > 4 else ""
            supply_str = parts[5].strip() if len(parts) > 5 else ""

            date_parts = date_str.split("/")
            year = int(date_parts[0])
            month = int(date_parts[1])
            day = int(date_parts[2])
            hour = int(time_str.split(":")[0])

            actual_mw = float(actual_str) * 10.0

            dt = datetime(year, month, day, hour)
            dow = dt.weekday()
            dt_key = dt.strftime("%Y-%m-%d %H:%M:%S")
            weather = (
                weather_lookup.get(dt_key)
                if weather_lookup
                else None
            ) or _TOKYO_MONTHLY_WEATHER[month]

            row: Dict[str, Any] = {
                "Datetime": dt_key,
                "Real_Used_Volume": round(actual_mw, 1),
                "Forecast_Temperature(\u00b0C)": weather["temp"],
                "Forecast_Humidity(%)": weather["humidity"],
                "Forecast_Solar(kWh/m\u00b2/day)": weather["solar"],
                "Forecast_WindSpeed(m/s)": weather["wind"],
                "Forecast_Rainfall(mm)": weather["rain"],
                "Forecast_CloudCover(0-10)": weather["cloud"],
                "Day_of_Week": _DOW_NAMES[dow],
                "Is_Holiday": _is_holiday(date(year, month, day)),
                "Is_Weekend": 1 if dow >= 5 else 0,
                "Season": _SEASON_FOR_MONTH[month],
                "Plant_Area": "Tokyo",
                "Gen_Capacity(MW)": 200.0,
                "Planned_Outage(MW)": 0.0,
            }

            if forecast_str:
                try:
                    row["TEPCO_Forecast_MW"] = round(float(forecast_str) * 10.0, 1)
                except ValueError:
                    pass
            if supply_str:
                try:
                    row["TEPCO_Supply_MW"] = round(float(supply_str) * 10.0, 1)
                except ValueError:
                    pass
            if utilization_str:
                try:
                    row["TEPCO_Utilization_Pct"] = float(utilization_str)
                except ValueError:
                    pass

            rows.append(row)
        except (ValueError, IndexError, KeyError):
            continue

    return rows


def import_tepco_historical(
    input_dir: str = DEFAULT_INPUT_DIR,
    output_path: str = DEFAULT_OUTPUT_PATH,
    fetch_weather: bool = True,
    weather_cache_only: bool = False,
) -> Dict[str, Any]:
    """Scan CSV files, parse all daily demand data, write training CSV.

    Args:
        fetch_weather: If True, fetch real hourly weather from Open-Meteo.
        weather_cache_only: If True, use cached weather files only (no API calls).

    Returns metadata dict with row counts and date range.
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        log.error("Input directory does not exist: %s", input_path)
        return {"success": False, "reason": f"directory_not_found: {input_path}"}

    csv_files = sorted(input_path.glob("*.csv"))
    if not csv_files:
        log.error("No CSV files found in %s", input_path)
        return {"success": False, "reason": "no_csv_files"}

    log.info("Found %d CSV files in %s", len(csv_files), input_path)

    weather_lookup: Optional[Dict[str, Dict[str, float]]] = None
    if fetch_weather or weather_cache_only:
        log.info("Building weather lookup from Open-Meteo...")
        weather_lookup = _build_weather_lookup(
            cache_dir=Path(_WEATHER_CACHE_DIR),
            fetch=fetch_weather and not weather_cache_only,
        )
        if not weather_lookup:
            log.warning("No weather data available — falling back to monthly averages")

    all_rows: List[Dict[str, Any]] = []
    errors = 0

    for csv_path in csv_files:
        try:
            raw = csv_path.read_bytes()
            rows = _parse_daily_csv(raw, csv_path.name, weather_lookup)
            all_rows.extend(rows)
        except Exception as exc:
            log.warning("Failed to parse %s: %s", csv_path.name, exc)
            errors += 1

    if not all_rows:
        log.error("No data rows parsed from %d CSV files", len(csv_files))
        return {"success": False, "reason": "no_data_parsed"}

    all_rows.sort(key=lambda r: r["Datetime"])

    # Deduplicate by Datetime (keep first occurrence)
    seen: set = set()
    deduped: List[Dict[str, Any]] = []
    for row in all_rows:
        key = row["Datetime"]
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    dupes_removed = len(all_rows) - len(deduped)
    if dupes_removed:
        log.info("Removed %d duplicate rows", dupes_removed)

    columns = [
        "Datetime", "Real_Used_Volume",
        "Forecast_Temperature(\u00b0C)", "Forecast_Humidity(%)",
        "Forecast_Solar(kWh/m\u00b2/day)", "Forecast_WindSpeed(m/s)",
        "Forecast_Rainfall(mm)", "Forecast_CloudCover(0-10)",
        "Day_of_Week", "Is_Holiday", "Is_Weekend", "Season",
        "Plant_Area", "Gen_Capacity(MW)", "Planned_Outage(MW)",
        "TEPCO_Forecast_MW", "TEPCO_Supply_MW", "TEPCO_Utilization_Pct",
    ]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(deduped)

    date_range = f"{deduped[0]['Datetime']} to {deduped[-1]['Datetime']}"
    demand_values = [r["Real_Used_Volume"] for r in deduped]

    temp_col = "Forecast_Temperature(\u00b0C)"
    unique_temps = len(set(r.get(temp_col, "") for r in deduped))
    weather_source = "open_meteo" if weather_lookup else "monthly_averages"

    summary = {
        "success": True,
        "output_path": str(out),
        "csv_count": len(csv_files),
        "row_count": len(deduped),
        "duplicates_removed": dupes_removed,
        "date_range": date_range,
        "demand_min_mw": min(demand_values),
        "demand_max_mw": max(demand_values),
        "demand_mean_mw": round(sum(demand_values) / len(demand_values), 1),
        "parse_errors": errors,
        "weather_source": weather_source,
        "unique_temperatures": unique_temps,
    }

    log.info(
        "Wrote %d rows to %s (range: %s, demand: %.0f-%.0f MW)",
        len(deduped), out, date_range,
        summary["demand_min_mw"], summary["demand_max_mw"],
    )
    return summary


def main():
    """CLI entry point: parse args and run the TEPCO historical import pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Bulk import historical TEPCO demand data from CSV files",
    )
    parser.add_argument(
        "--input", default=DEFAULT_INPUT_DIR,
        help=f"Directory containing TEPCO CSV files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--no-weather", action="store_true",
        help="Skip Open-Meteo weather fetch, use monthly averages",
    )
    parser.add_argument(
        "--weather-cache-only", action="store_true",
        help="Use cached weather files only, no API calls",
    )
    args = parser.parse_args()

    result = import_tepco_historical(
        input_dir=args.input,
        output_path=args.output,
        fetch_weather=not args.no_weather,
        weather_cache_only=args.weather_cache_only,
    )

    if result.get("success"):
        print(f"\nImport complete:")
        print(f"  CSVs parsed:     {result['csv_count']}")
        print(f"  Rows written:    {result['row_count']}")
        print(f"  Duplicates:      {result['duplicates_removed']}")
        print(f"  Date range:      {result['date_range']}")
        print(f"  Demand (MW):     {result['demand_min_mw']:.0f} - {result['demand_max_mw']:.0f} (mean: {result['demand_mean_mw']:.0f})")
        print(f"  Parse errors:    {result['parse_errors']}")
        print(f"  Weather source:  {result['weather_source']}")
        print(f"  Unique temps:    {result['unique_temperatures']}")
        print(f"  Output:          {result['output_path']}")
    else:
        print(f"\nImport failed: {result.get('reason', 'unknown')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
