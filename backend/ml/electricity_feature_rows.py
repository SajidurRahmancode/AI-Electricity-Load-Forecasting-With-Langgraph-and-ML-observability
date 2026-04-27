"""Constants and pure functions for electricity feature-row construction.

Extracted from ElectricityModelService — no service/model state access.
"""

from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.infrastructure.holiday_calendar import is_school_break
from backend.ml.event_detector import is_major_event

# ─── Defaults (training-data medians used when caller omits a value) ─────────

DEFAULTS = {
    "gen_capacity_mw":    200.0,
    "planned_outage_mw":  0.0,
    "plant_number":       5,
    "belnder_forecast":   1076.5,
    "bidding_volume":     1056.1,
    "real_buying_volume": 1067.5,
    "user_amount":        18481,
    "weather_var_idx":    0.0,
    "forecast_temp":      16.6,
    "forecast_humidity":  64.5,
    "forecast_solar":     4.5,
    "forecast_wind":      6.0,
    "forecast_rain":      4.8,
    "forecast_cloud":     3.3,
}

# Lowercase day-of-week string → integer (Monday=0 … Sunday=6)
DOW_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2,
    "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}

# Calendar month (1–12) → season label used as a categorical feature
SEASON_FOR_MONTH = {
    1: "Winter", 2: "Winter", 3: "Spring",
    4: "Spring", 5: "Spring", 6: "Summer",
    7: "Summer", 8: "Summer", 9: "Autumn",
    10: "Autumn", 11: "Autumn", 12: "Winter",
}


def build_feature_row(
    load_lag_values: Dict[str, float],
    **kwargs: Any,
) -> Tuple[pd.DataFrame, List[str]]:
    """Construct a single-row DataFrame with all required model features.

    Args:
        load_lag_values: Dict mapping lag feature names (e.g.
            ``Real_Used_Volume_Lag_1H``) to floats. Must be pre-resolved
            by the caller via ``lag_hydration.resolve_load_lag_values``.
        **kwargs: Prediction context — accepted keys include
            ``datetime_str``, ``location``, ``day_of_week``, ``season``,
            ``is_weekend``, ``is_holiday``, ``forecast_temp``,
            ``forecast_humidity``, ``forecast_solar``, ``forecast_wind``,
            ``forecast_rain``, ``forecast_cloud``, ``belnder_forecast``,
            ``gen_capacity_mw``, ``planned_outage_mw``, and weather-lag
            overrides. Missing keys fall back to ``DEFAULTS``.

    Returns:
        Tuple of (single-row DataFrame aligned to model feature_names,
        list of degraded-reason strings propagated from lag resolution).
    """
    dt_str = kwargs.get("datetime_str") or datetime.now().isoformat()
    dt = pd.to_datetime(dt_str)

    dow_str = str(kwargs.get("day_of_week", "Monday")).strip().lower()
    dow_num = DOW_MAP.get(dow_str, dt.weekday())

    month = dt.month
    season = kwargs.get("season") or SEASON_FOR_MONTH.get(month, "Spring")
    location = kwargs.get("location", "Tokyo")

    is_weekend = 1 if dow_num >= 5 else int(kwargs.get("is_weekend", 0))
    is_holiday = int(kwargs.get("is_holiday", 0))

    gen_cap = float(kwargs.get("gen_capacity_mw", DEFAULTS["gen_capacity_mw"]))
    outage = float(kwargs.get("planned_outage_mw", DEFAULTS["planned_outage_mw"]))

    row = {
        "year":              dt.year,
        "month":             month,
        "day":               dt.day,
        "hour":              dt.hour,
        "minute":            dt.minute,
        "day_of_month":      dt.day,
        "hour_sin":          np.sin(2 * np.pi * dt.hour / 24),
        "hour_cos":          np.cos(2 * np.pi * dt.hour / 24),
        "month_sin":         np.sin(2 * np.pi * month / 12),
        "month_cos":         np.cos(2 * np.pi * month / 12),
        "day_of_week_num":   dow_num,
        "Plant_Number":      int(kwargs.get("plant_number", DEFAULTS["plant_number"])),
        "Gen_Capacity(MW)":  gen_cap,
        "Planned_Outage(MW)": outage,
        "net_capacity":      gen_cap - outage,
        "BELNDER_Forecast_Volume": float(kwargs.get("belnder_forecast", DEFAULTS["belnder_forecast"])),
        "Bidding_Volume":    float(kwargs.get("bidding_volume", DEFAULTS["bidding_volume"])),
        "Real_Buying_Volume": float(kwargs.get("real_buying_volume", DEFAULTS["real_buying_volume"])),
        "Forecast_Temperature(°C)":    float(kwargs.get("forecast_temp", DEFAULTS["forecast_temp"])),
        "Forecast_Humidity(%)":        float(kwargs.get("forecast_humidity", DEFAULTS["forecast_humidity"])),
        "Forecast_Solar(kWh/m²/day)":  float(kwargs.get("forecast_solar", DEFAULTS["forecast_solar"])),
        "Forecast_WindSpeed(m/s)":     float(kwargs.get("forecast_wind", DEFAULTS["forecast_wind"])),
        "Forecast_Rainfall(mm)":       float(kwargs.get("forecast_rain", DEFAULTS["forecast_rain"])),
        "Forecast_CloudCover(0-10)":   float(kwargs.get("forecast_cloud", DEFAULTS["forecast_cloud"])),
        "Forecast_Temp_Lag_1H": float(
            kwargs.get("forecast_temp_lag_1h", kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
        ),
        "Forecast_Temp_Lag_24H": float(
            kwargs.get("forecast_temp_lag_24h", kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
        ),
        "Forecast_Temp_Lag_3H": float(
            kwargs.get("forecast_temp_lag_3h", kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
        ),
        "Forecast_Temp_Lag_12H": float(
            kwargs.get("forecast_temp_lag_12h", kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
        ),
        "Forecast_Temp_Lag_48H": float(
            kwargs.get("forecast_temp_lag_48h", kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
        ),
        "Forecast_Humidity_Lag_1H": float(
            kwargs.get("forecast_humidity_lag_1h", kwargs.get("forecast_humidity", DEFAULTS["forecast_humidity"]))
        ),
        "Forecast_Humidity_Lag_24H": float(
            kwargs.get("forecast_humidity_lag_24h", kwargs.get("forecast_humidity", DEFAULTS["forecast_humidity"]))
        ),
        "Forecast_Wind_Lag_1H": float(
            kwargs.get("forecast_wind_lag_1h", kwargs.get("forecast_wind", DEFAULTS["forecast_wind"]))
        ),
        "Forecast_Temp_RollingMean_6H": float(
            kwargs.get("forecast_temp_rolling_mean_6h", kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
        ),
        "Forecast_Temp_RollingStd_24H": float(kwargs.get("forecast_temp_rolling_std_24h", 0.0)),
        "Forecast_Humidity_RollingMean_6H": float(
            kwargs.get("forecast_humidity_rolling_mean_6h", kwargs.get("forecast_humidity", DEFAULTS["forecast_humidity"]))
        ),
        "Forecast_Rainfall_RollingSum_6H": float(
            kwargs.get("forecast_rainfall_rolling_sum_6h", kwargs.get("forecast_rain", DEFAULTS["forecast_rain"]))
        ),
        "Real_Used_Volume_Lag_1H": float(load_lag_values["Real_Used_Volume_Lag_1H"]),
        "Real_Used_Volume_Lag_2H": float(load_lag_values["Real_Used_Volume_Lag_2H"]),
        "Real_Used_Volume_Lag_4H": float(load_lag_values["Real_Used_Volume_Lag_4H"]),
        "Real_Used_Volume_Lag_12H": float(load_lag_values["Real_Used_Volume_Lag_12H"]),
        "Real_Used_Volume_Lag_24H": float(load_lag_values["Real_Used_Volume_Lag_24H"]),
        "Real_Used_Volume_Lag_48H": float(load_lag_values["Real_Used_Volume_Lag_48H"]),
        "Real_Used_Volume_Lag_7D": float(load_lag_values["Real_Used_Volume_Lag_7D"]),
        "Real_Used_Volume_RollingMean_4H": float(load_lag_values["Real_Used_Volume_RollingMean_4H"]),
        "Real_Used_Volume_RollingMean_24H": float(load_lag_values["Real_Used_Volume_RollingMean_24H"]),
        "Real_Used_Volume_RollingStd_24H": float(load_lag_values["Real_Used_Volume_RollingStd_24H"]),
        "Real_Used_Volume_RollingMax_24H": float(load_lag_values["Real_Used_Volume_RollingMax_24H"]),
        "Weather_Variability_Index": float(kwargs.get("weather_var_idx", DEFAULTS["weather_var_idx"])),
        "Is_Holiday":        is_holiday,
        "Is_Weekend":        is_weekend,
        "Is_School_Break": int(
            kwargs.get("is_school_break", 1 if is_school_break(dt.date()) else 0)
        ),
        "Is_Major_Event": int(
            kwargs.get("is_major_event", 1 if is_major_event(dt.date(), location) else 0)
        ),
        "User_Amount":       int(kwargs.get("user_amount", DEFAULTS["user_amount"])),
        "Season":            season,
    }
    return pd.DataFrame([row]), kwargs.get("_lag_reasons", [])


def heuristic_fallback_estimate(**kwargs: Any) -> Tuple[float, float, float]:
    """Deterministic emergency estimate when trained artifacts are unavailable.

    Uses ``belnder_forecast`` as base load and applies diurnal, temperature,
    humidity, weekend, and holiday multipliers.

    Args:
        **kwargs: Same keys as ``build_feature_row`` — at minimum
            ``belnder_forecast``, ``forecast_temp``, ``forecast_humidity``,
            ``is_holiday``, ``day_of_week``, ``datetime_str``.

    Returns:
        Tuple of (point_prediction_mw, lower_bound_mw, upper_bound_mw).
    """
    dt_str = kwargs.get("datetime_str") or datetime.now().isoformat()
    dt = pd.to_datetime(dt_str)

    base = float(kwargs.get("belnder_forecast", DEFAULTS["belnder_forecast"]))
    temp = float(kwargs.get("forecast_temp", DEFAULTS["forecast_temp"]))
    humidity = float(kwargs.get("forecast_humidity", DEFAULTS["forecast_humidity"]))
    is_holiday = int(kwargs.get("is_holiday", 0))

    dow_str = str(kwargs.get("day_of_week", dt.strftime("%A"))).strip().lower()
    dow_num = DOW_MAP.get(dow_str, dt.weekday())
    is_weekend = 1 if dow_num >= 5 else int(kwargs.get("is_weekend", 0))

    hour_float = dt.hour + (dt.minute / 60.0)
    diurnal_component = 0.08 * np.sin(2 * np.pi * hour_float / 24)

    temp_component = 0.012 * (temp - 18.0)
    humidity_component = 0.002 * ((humidity - 60.0) / 10.0)
    weekend_component = -0.03 if is_weekend else 0.0
    holiday_component = -0.05 if is_holiday else 0.0

    multiplier = 1.0 + diurnal_component + temp_component + humidity_component + weekend_component + holiday_component
    pred = max(100.0, base * multiplier)

    band_pct = max(0.18, min(0.35, 0.20 + abs(temp_component) + abs(diurnal_component) / 2))
    lower = max(0.0, pred * (1 - band_pct))
    upper = pred * (1 + band_pct)
    return float(pred), float(lower), float(upper)


def interpolate_hourly_temp(hour: int, temp_min: float, temp_max: float) -> float:
    """Interpolate temperature (°C) for a given hour between daily min and max.

    Uses a sinusoidal approximation: minimum around 05:00, maximum around 14:00.

    Args:
        hour: Hour of day (0–23).
        temp_min: Daily minimum temperature in °C.
        temp_max: Daily maximum temperature in °C.

    Returns:
        Estimated temperature in °C at the given hour.
    """
    phase = 2 * np.pi * ((hour - 5) % 24) / 24.0
    mid = (temp_min + temp_max) / 2.0
    amp = (temp_max - temp_min) / 2.0
    return float(mid - amp * np.cos(phase))
