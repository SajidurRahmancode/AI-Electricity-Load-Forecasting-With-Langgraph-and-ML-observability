# We simulate realistic, seasonally-accurate weather patterns for Japan here without needing
# live meteorological APIs or database lookups. Using deterministic math keeps our test suite 100% reliable.

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional

# Japan climate lookup table
# month → (avg_temp °C, spread °C, humidity %, solar kWh/m²/d,
#           wind m/s, rain mm, cloud 0-10)
# Derived from Tokyo/Japan meteorological normals (JMA 1991-2020).

@dataclass(frozen=True)
class MonthlyClimateNormal:
    avg_temp: float
    spread: float
    humidity: float
    solar: float
    wind: float
    rain: float
    cloud: float


@dataclass
class SyntheticDayWeather:
    forecast_temp: float
    _temp_min: float
    _temp_max: float
    forecast_humidity: float
    forecast_solar: float
    forecast_wind: float
    forecast_rain: float
    forecast_cloud: float

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


_JAPAN_CLIMATE: Dict[int, MonthlyClimateNormal] = {
    1:  MonthlyClimateNormal( 5.0, 8.0, 52.0, 3.2, 5.0,  2.0, 4.0),   # Jan — cold, dry
    2:  MonthlyClimateNormal( 6.0, 8.0, 54.0, 3.8, 5.5,  3.0, 4.0),   # Feb
    3:  MonthlyClimateNormal(10.0, 9.0, 57.0, 4.5, 5.5,  4.0, 4.5),   # Mar — warming
    4:  MonthlyClimateNormal(15.0, 9.0, 63.0, 5.2, 5.0,  5.0, 5.0),   # Apr — spring
    5:  MonthlyClimateNormal(20.0, 8.0, 66.0, 5.5, 5.0,  6.0, 5.0),   # May
    6:  MonthlyClimateNormal(23.0, 7.0, 78.0, 4.2, 5.0, 12.0, 7.0),   # Jun — rainy season
    7:  MonthlyClimateNormal(27.0, 7.0, 78.0, 5.5, 5.5,  8.0, 5.5),   # Jul — hot, humid
    8:  MonthlyClimateNormal(29.0, 7.0, 76.0, 5.8, 5.5,  7.0, 5.0),   # Aug — peak summer
    9:  MonthlyClimateNormal(25.0, 8.0, 75.0, 4.5, 5.5, 10.0, 6.0),   # Sep — typhoon season
    10: MonthlyClimateNormal(19.0, 9.0, 68.0, 4.2, 5.0,  5.0, 5.0),   # Oct — autumn
    11: MonthlyClimateNormal(13.0, 9.0, 62.0, 3.5, 5.0,  3.0, 4.5),   # Nov
    12: MonthlyClimateNormal( 8.0, 8.0, 56.0, 3.0, 5.0,  2.0, 4.0),   # Dec — cold, dry
}


def generate_day_features(month: int, day_offset: int) -> Dict[str, float]:
    # Generates a single day's weather profile using smooth mathematical waves. This ensures adjacent days
    # have natural temperature and humidity shifts while staying perfectly predictable for our automated tests.
    norm = _JAPAN_CLIMATE[month]

    # Sinusoidal variation — different frequencies per feature to avoid
    # all features peaking/troughing on the same day.
    temp_var  = math.sin(day_offset * 1.7) * norm.spread * 0.3
    hum_var   = math.cos(day_offset * 1.1) * 5.0
    sol_var   = math.sin(day_offset * 0.8) * 0.8
    wind_var  = math.cos(day_offset * 1.2) * 1.5
    rain_var  = math.sin(day_offset * 2.1) * 2.0
    cloud_var = math.sin(day_offset * 0.9) * 1.5

    day_temp = round(norm.avg_temp + temp_var, 1)

    res = SyntheticDayWeather(
        forecast_temp=day_temp,
        _temp_min=round(day_temp - norm.spread / 2.0, 1),
        _temp_max=round(day_temp + norm.spread / 2.0, 1),
        forecast_humidity=round(max(30.0, min(95.0, norm.humidity + hum_var)),  1),
        forecast_solar=round(max(0.5,  norm.solar  + sol_var),            1),
        forecast_wind=round(max(1.0,  norm.wind + wind_var),           1),
        forecast_rain=round(max(0.0,  norm.rain + rain_var),           1),
        forecast_cloud=round(max(0.0,  min(10.0, norm.cloud + cloud_var)), 1),
    )
    return res.to_dict()


def generate_daily_series(
    days: int,
    month: Optional[int] = None,
) -> List[Dict[str, float]]:
    # Builds out a multi-day series of synthetic weather features, aligning the baseline with the target calendar month.
    m = month if month is not None else datetime.now().month
    m = max(1, min(12, int(m)))
    return [generate_day_features(m, i) for i in range(days)]
