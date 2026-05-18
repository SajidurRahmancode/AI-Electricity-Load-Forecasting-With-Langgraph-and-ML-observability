# This script handles the bulk ingestion of raw TEPCO electricity demand CSVs, converting
# legacy Shift-JIS encoding and Japanese power units into clean, training-ready MW series.

from __future__ import annotations
import argparse
import csv
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import date, datetime
from operator import itemgetter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from backend.services.electricity_model_service import SEASON_FOR_MONTH as _SEASON_FOR_MONTH

log = logging.getLogger(__name__)

DEFAULT_INPUT_DIR = "data/tepco_raw"
DEFAULT_OUTPUT_PATH = "data/real_training_data.csv"

_DOW_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

_OUTPUT_COLUMNS = [
    "Datetime", "Real_Used_Volume",
    "Forecast_Temperature(\u00b0C)", "Forecast_Humidity(%)",
    "Forecast_Solar(kWh/m\u00b2/day)", "Forecast_WindSpeed(m/s)",
    "Forecast_Rainfall(mm)", "Forecast_CloudCover(0-10)",
    "Day_of_Week", "Is_Holiday", "Is_Weekend", "Season",
    "Plant_Area", "Gen_Capacity(MW)", "Planned_Outage(MW)",
    "TEPCO_Forecast_MW", "TEPCO_Supply_MW", "TEPCO_Utilization_Pct",
]


@dataclass(frozen=True)
class MonthlyWeatherNormal:
    temp: float
    humidity: float
    solar: float
    wind: float
    rain: float
    cloud: float


@dataclass
class ImportSummaryPayload:
    success: bool
    output_path: Optional[str] = None
    csv_count: int = 0
    row_count: int = 0
    duplicates_removed: int = 0
    date_range: Optional[str] = None
    demand_min_mw: float = 0.0
    demand_max_mw: float = 0.0
    demand_mean_mw: float = 0.0
    parse_errors: int = 0
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


# Tokyo monthly climatological averages (JMA 1991-2020 normals).
# Used as fallback weather values when Open-Meteo data is unavailable.
_TOKYO_MONTHLY_WEATHER: Dict[int, MonthlyWeatherNormal] = {
    1:  MonthlyWeatherNormal(5.2,  52.0, 3.2, 3.4, 1.7, 3.8),
    2:  MonthlyWeatherNormal(5.7,  53.0, 3.5, 3.5, 1.8, 4.2),
    3:  MonthlyWeatherNormal(8.7,  56.0, 4.0, 3.8, 3.5, 5.0),
    4:  MonthlyWeatherNormal(13.9, 62.0, 4.5, 3.5, 4.2, 5.5),
    5:  MonthlyWeatherNormal(18.2, 68.0, 5.0, 3.2, 4.5, 5.8),
    6:  MonthlyWeatherNormal(21.4, 75.0, 4.0, 2.8, 6.5, 7.0),
    7:  MonthlyWeatherNormal(25.0, 77.0, 4.5, 2.9, 5.2, 6.5),
    8:  MonthlyWeatherNormal(26.4, 73.0, 5.0, 2.8, 4.0, 5.5),
    9:  MonthlyWeatherNormal(22.8, 69.0, 3.8, 2.7, 6.2, 6.2),
    10: MonthlyWeatherNormal(17.5, 65.0, 3.5, 2.8, 5.5, 5.5),
    11: MonthlyWeatherNormal(12.1, 60.0, 3.2, 2.9, 2.8, 4.5),
    12: MonthlyWeatherNormal(7.6,  56.0, 3.0, 3.2, 1.8, 3.8),
}

# Approximate Japanese public holiday (month, day) ranges.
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
            if date(d.year, sm, sd) <= d <= date(d.year, em, ed):
                return 1
        except ValueError:
            continue
    return 0


def _decode_csv_text(raw_bytes: bytes) -> str:
    """Decode bytes using Shift-JIS first, then UTF-8 fallback.(TEPCO CSV files are usually encoded with Shift-JIS (Japanese encoding).) """
    for encoding in ("shift_jis", "utf-8"):
        try:
            return raw_bytes.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _iter_data_rows(text: str) -> Iterable[List[str]]:
    """Yield TEPCO data rows after DATE,TIME header marker."""
    in_data_section = False
    for row in csv.reader(text.splitlines()):
        if not row:
            continue

        first = row[0].strip().upper() if len(row) > 0 else ""
        second = row[1].strip().upper() if len(row) > 1 else ""

        if not in_data_section:
            if first == "DATE" and second == "TIME":
                in_data_section = True
            continue

        yield row


def _try_parse_optional(
    row: List[str],
    index: int,
    out: Dict[str, Any],
    key: str,
    *,
    multiplier: float = 1.0,
    round_digits: int | None = None,
) -> None:
    # Safely extracts optional numeric columns from a CSV row, preventing the whole import
    # from crashing if older TEPCO files happen to be missing certain fields.
    if len(row) <= index:
        return

    raw = row[index].strip()
    if not raw:
        return

    try:
        value = float(raw) * multiplier
    except ValueError:
        return

    out[key] = round(value, round_digits) if round_digits is not None else value


def _parse_daily_csv(raw_bytes: bytes) -> List[Dict[str, Any]]:
    # Decodes and parses a single day's demand CSV, matching hourly records with our Tokyo climate normals.
    text = _decode_csv_text(raw_bytes)
    rows: List[Dict[str, Any]] = []

    for parts in _iter_data_rows(text):
        if len(parts) < 4:
            continue

        try:
            date_str = parts[0].strip()
            time_str = parts[1].strip()
            actual_str = parts[2].strip()

            year, month, day = (int(x) for x in date_str.split("/"))
            hour = int(time_str.split(":")[0])
            actual_mw = float(actual_str) * 10.0

            weather = _TOKYO_MONTHLY_WEATHER.get(month)
            if weather is None:
                continue

            dt = datetime(year, month, day, hour)
            dow = dt.weekday()

            row: Dict[str, Any] = {
                "Datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Real_Used_Volume": round(actual_mw, 1),
                "Forecast_Temperature(\u00b0C)": weather.temp,
                "Forecast_Humidity(%)": weather.humidity,
                "Forecast_Solar(kWh/m\u00b2/day)": weather.solar,
                "Forecast_WindSpeed(m/s)": weather.wind,
                "Forecast_Rainfall(mm)": weather.rain,
                "Forecast_CloudCover(0-10)": weather.cloud,
                "Day_of_Week": _DOW_NAMES[dow],
                "Is_Holiday": _is_holiday(date(year, month, day)),
                "Is_Weekend": 1 if dow >= 5 else 0,
                "Season": _SEASON_FOR_MONTH[month],
                "Plant_Area": "Tokyo",
                "Gen_Capacity(MW)": 200.0,
                "Planned_Outage(MW)": 0.0,
            }

            _try_parse_optional(parts, 3, row, "TEPCO_Forecast_MW", multiplier=10.0, round_digits=1)
            _try_parse_optional(parts, 5, row, "TEPCO_Supply_MW", multiplier=10.0, round_digits=1)
            _try_parse_optional(parts, 4, row, "TEPCO_Utilization_Pct")

            rows.append(row)
        except (ValueError, IndexError, KeyError):
            continue

    return rows


def _dedupe_by_datetime(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Cleans up the combined dataset by stripping out any duplicate hourly entries.
    seen: set[str] = set()
    deduped: List[Dict[str, Any]] = []

    for row in rows:
        dt_key = row["Datetime"]
        if dt_key in seen:
            continue
        seen.add(dt_key)
        deduped.append(row)

    return deduped


def import_tepco_historical(
    input_dir: str = DEFAULT_INPUT_DIR,
    output_path: str = DEFAULT_OUTPUT_PATH,
) -> Dict[str, Any]:
    # Scans our raw data directory, parses every CSV found, and writes out a unified training file.
    input_path = Path(input_dir)
    if not input_path.exists():
        log.error("Input directory does not exist: %s", input_path)
        return ImportSummaryPayload(success=False, reason=f"directory_not_found: {input_path}").to_dict()

    csv_files = sorted(input_path.glob("*.csv"))
    if not csv_files:
        log.error("No CSV files found in %s", input_path)
        return ImportSummaryPayload(success=False, reason="no_csv_files").to_dict()

    log.info("Found %d CSV files in %s", len(csv_files), input_path)

    all_rows: List[Dict[str, Any]] = []
    errors = 0

    for csv_path in csv_files:
        try:
            parsed = _parse_daily_csv(csv_path.read_bytes())
            all_rows.extend(parsed)
            log.info("Parsed %s: %d rows", csv_path.name, len(parsed))
        except Exception as exc:
            log.warning("Failed to parse %s: %s", csv_path.name, exc)
            errors += 1

    if not all_rows:
        log.error("No data rows parsed from %d CSV files", len(csv_files))
        return ImportSummaryPayload(success=False, reason="no_data_parsed").to_dict()

    all_rows.sort(key=itemgetter("Datetime"))
    deduped = _dedupe_by_datetime(all_rows)

    dupes_removed = len(all_rows) - len(deduped)
    if dupes_removed:
        log.info("Removed %d duplicate rows", dupes_removed)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(deduped)

    date_range = f"{deduped[0]['Datetime']} to {deduped[-1]['Datetime']}"
    demand_values = [r["Real_Used_Volume"] for r in deduped]

    summary = ImportSummaryPayload(
        success=True,
        output_path=str(out),
        csv_count=len(csv_files),
        row_count=len(deduped),
        duplicates_removed=dupes_removed,
        date_range=date_range,
        demand_min_mw=min(demand_values),
        demand_max_mw=max(demand_values),
        demand_mean_mw=round(sum(demand_values) / len(demand_values), 1),
        parse_errors=errors,
    )

    log.info(
        "Wrote %d rows to %s (range: %s, demand: %.0f-%.0f MW)",
        len(deduped), out, date_range,
        summary.demand_min_mw, summary.demand_max_mw,
    )
    return summary.to_dict()


def main() -> None:
    # Wires up our command-line interface so administrators can run the import pipeline with custom paths.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Bulk import historical TEPCO demand data from CSV files",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing TEPCO CSV files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH})",
    )
    args = parser.parse_args()

    result = import_tepco_historical(
        input_dir=args.input,
        output_path=args.output,
    )

    if result.get("success"):
        print("\nImport complete:")
        print(f"  CSVs parsed:     {result['csv_count']}")
        print(f"  Rows written:    {result['row_count']}")
        print(f"  Duplicates:      {result['duplicates_removed']}")
        print(f"  Date range:      {result['date_range']}")
        print(
            "  Demand (MW):     "
            f"{result['demand_min_mw']:.0f} - {result['demand_max_mw']:.0f} "
            f"(mean: {result['demand_mean_mw']:.0f})"
        )
        print(f"  Parse errors:    {result['parse_errors']}")
        print(f"  Output:          {result['output_path']}")
    else:
        print(f"\nImport failed: {result.get('reason', 'unknown')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
