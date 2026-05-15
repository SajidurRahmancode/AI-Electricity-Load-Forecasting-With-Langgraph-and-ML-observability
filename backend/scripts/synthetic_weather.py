"""Synthetic weather generator for electricity load forecasting.

Produces seasonally-aware, day-varying weather features based on
real Japan climate averages. Replaces live JMA scraping with a
deterministic, zero-dependency generator.

No network calls, no DB, no Flask app context required.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Japan climate lookup table
# month → (avg_temp °C, spread °C, humidity %, solar kWh/m²/d,
#           wind m/s, rain mm, cloud 0-10)
# Derived from Tokyo/Japan meteorological normals (JMA 1991-2020).
# ---------------------------------------------------------------------------

_JAPAN_CLIMATE: Dict[int, tuple] = {
    1:  ( 5.0, 8.0, 52, 3.2, 5.0,  2.0, 4.0),   # Jan — cold, dry
    2:  ( 6.0, 8.0, 54, 3.8, 5.5,  3.0, 4.0),   # Feb
    3:  (10.0, 9.0, 57, 4.5, 5.5,  4.0, 4.5),   # Mar — warming
    4:  (15.0, 9.0, 63, 5.2, 5.0,  5.0, 5.0),   # Apr — spring
    5:  (20.0, 8.0, 66, 5.5, 5.0,  6.0, 5.0),   # May
    6:  (23.0, 7.0, 78, 4.2, 5.0, 12.0, 7.0),   # Jun — rainy season
    7:  (27.0, 7.0, 78, 5.5, 5.5,  8.0, 5.5),   # Jul — hot, humid
    8:  (29.0, 7.0, 76, 5.8, 5.5,  7.0, 5.0),   # Aug — peak summer
    9:  (25.0, 8.0, 75, 4.5, 5.5, 10.0, 6.0),   # Sep — typhoon season
    10: (19.0, 9.0, 68, 4.2, 5.0,  5.0, 5.0),   # Oct — autumn
    11: (13.0, 9.0, 62, 3.5, 5.0,  3.0, 4.5),   # Nov
    12: ( 8.0, 8.0, 56, 3.0, 5.0,  2.0, 4.0),   # Dec — cold, dry
}


def generate_day_features(month: int, day_offset: int) -> Dict[str, float]:
    """Return one day's synthetic weather feature dict.

    Uses sinusoidal variation keyed on *day_offset* so adjacent days
    differ realistically without being random (deterministic = testable).

    Args:
        month:      Calendar month (1–12).
        day_offset: Day index within the forecast horizon (0 = today).

    Returns:
        Dict with keys matching ElectricityModelService feature names:
        ``forecast_temp``, ``forecast_humidity``, ``forecast_solar``,
        ``forecast_wind``, ``forecast_rain``, ``forecast_cloud``,
        plus private ``_temp_min`` / ``_temp_max`` used by the pipeline's
        hourly temperature interpolation.
    """
    avg, spread, hum, sol, wind, rain, cloud = _JAPAN_CLIMATE[month]

    # Sinusoidal variation — different frequencies per feature to avoid
    # all features peaking/troughing on the same day.
    temp_var  = math.sin(day_offset * 1.7) * spread * 0.3
    hum_var   = math.cos(day_offset * 1.1) * 5.0
    sol_var   = math.sin(day_offset * 0.8) * 0.8
    wind_var  = math.cos(day_offset * 1.2) * 1.5
    rain_var  = math.sin(day_offset * 2.1) * 2.0
    cloud_var = math.sin(day_offset * 0.9) * 1.5

    day_temp = round(avg + temp_var, 1)

    return {
        "forecast_temp":     day_temp,
        "_temp_min":         round(day_temp - spread / 2.0, 1),
        "_temp_max":         round(day_temp + spread / 2.0, 1),
        "forecast_humidity": round(max(30.0, min(95.0, hum + hum_var)),  1),
        "forecast_solar":    round(max(0.5,  sol  + sol_var),            1),
        "forecast_wind":     round(max(1.0,  wind + wind_var),           1),
        "forecast_rain":     round(max(0.0,  rain + rain_var),           1),
        "forecast_cloud":    round(max(0.0,  min(10.0, cloud + cloud_var)), 1),
    }


def generate_daily_series(
    days: int,
    month: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Return a list of per-day feature dicts ready for the forecast pipeline.

    Args:
        days:   Number of forecast days (1–14).
        month:  Calendar month (1–12). Defaults to the current month.

    Returns:
        List of *days* dicts, each produced by :func:`generate_day_features`.
    """
    m = month if month is not None else datetime.now().month
    m = max(1, min(12, int(m)))
    return [generate_day_features(m, i) for i in range(days)]
