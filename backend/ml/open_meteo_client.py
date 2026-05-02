import json
import logging
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger(__name__)

OPEN_METEO_BASE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_PARAMS = (
    "hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,"
    "precipitation,cloud_cover,shortwave_radiation"
    "&latitude=35.6762&longitude=139.6503&timezone=Asia/Tokyo"
)
WEATHER_CACHE_DIR = "data/open_meteo_cache"

YEARLY_CHUNKS = [
    ("2022-04-01", "2023-03-31"),
    ("2023-04-01", "2024-03-31"),
    ("2024-04-01", "2025-03-31"),
    ("2025-04-01", "2025-12-31"),
    ("2026-01-01", "2026-04-18"),
]

def fetch_open_meteo_chunk(start: str, end: str, cache_dir: Path) -> Optional[dict]:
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

    url = f"{OPEN_METEO_BASE}?{OPEN_METEO_PARAMS}&start_date={start}&end_date={end}"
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

def build_weather_lookup(cache_dir: Path, fetch: bool = True) -> Dict[str, Dict[str, float]]:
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

    for start, end in YEARLY_CHUNKS:
        if fetch:
            data = fetch_open_meteo_chunk(start, end, cache_path)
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
