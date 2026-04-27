"""Feature engineering utilities for electricity load forecasting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from backend.ml.event_detector import is_major_event
from backend.infrastructure.holiday_calendar import is_school_break

log = logging.getLogger(__name__)


# ── Forward-forecast feature tiers ──────────────────────────────────────────
# Tier A: Always available at inference (calendar + weather from JMA/request)
# Tier B: Available via self-bootstrap buffer during multi-hour forecasts
# Tier C: Never available in forward forecasting (BELNDER, Bidding, long lags)
#
# Training with --forward-features uses only Tier A + B, forcing the model to
# learn from features that actually carry signal during real-time inference.

TIER_A_FEATURES = [
    "hour", "hour_sin", "hour_cos",
    "month", "month_sin", "month_cos",
    "day_of_week_num", "Is_Weekend", "Is_Holiday", "Is_School_Break",
    "Forecast_Temperature(°C)", "Forecast_Humidity(%)", "Forecast_CloudCover(0-10)",
    "Season",
]

TIER_B_FEATURES = [
    "Real_Used_Volume_Lag_1H",
    "Real_Used_Volume_Lag_2H",
    "Real_Used_Volume_Lag_4H",
    "Real_Used_Volume_Lag_12H",
    "Real_Used_Volume_Lag_24H",
    "Real_Used_Volume_RollingMean_4H",
    "Real_Used_Volume_RollingMean_24H",
]

# Union of Tier A + B — the feature set used when training with --forward-features
FORWARD_FORECAST_FEATURES = TIER_A_FEATURES + TIER_B_FEATURES

# Columns that are constants or fully NaN — always dropped
DROP_COLS = [
    "Plant_Area",
    "Plant_Type",
    "Plant_Volume",
    "Non_Renewable_Supply_URL",
    "Holiday_Name",
    "Actual_Temperature(°C)",
    "Actual_Humidity(%)",
    "Actual_Solar(kWh/m²/day)",
    "Actual_WindSpeed(m/s)",
    "Actual_Rainfall(mm)",
    "Actual_CloudCover(0-10)",
]


def build_features(df: pd.DataFrame, keep_datetime: bool = False) -> pd.DataFrame:
    """Extract and enrich predictive features from raw half-hourly rows.

    Adds cyclical time encodings, weather lags/rolling stats, load lags,
    calendar flags (school break, major event), and drops constant columns.

    Args:
        df: Raw DataFrame with at minimum ``Datetime``, ``Day_of_Week``,
            ``Gen_Capacity(MW)``, ``Planned_Outage(MW)``, weather forecast
            columns, and ``Real_Used_Volume`` (target).
        keep_datetime: If ``True``, retain the ``Datetime`` column in output.

    Returns:
        Feature-enriched DataFrame sorted by datetime, ready for model training.
    """
    log.debug("build_features called: rows=%d cols=%d keep_datetime=%s", len(df), len(df.columns), keep_datetime)

    df = df.copy()

    df["Datetime"] = pd.to_datetime(df["Datetime"])
    # Ensure lag and rolling features follow temporal order.
    df = df.sort_values("Datetime").reset_index(drop=True)
    df["hour"] = df["Datetime"].dt.hour
    df["minute"] = df["Datetime"].dt.minute
    df["month"] = df["Datetime"].dt.month
    df["day_of_month"] = df["Datetime"].dt.day
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    dow_map = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6,
    }
    df["day_of_week_num"] = df["Day_of_Week"].map(dow_map)

    df["net_capacity"] = df["Gen_Capacity(MW)"] - df["Planned_Outage(MW)"]

    temp_col = (
        "Forecast_Temperature(°C)"
        if "Forecast_Temperature(°C)" in df.columns
        else "Forecast_Temperature(Â°C)"
    )
    humidity_col = "Forecast_Humidity(%)"

    if temp_col in df.columns:
        temp_series = pd.to_numeric(df[temp_col], errors="coerce")
        df["Forecast_Temp_Lag_1H"] = temp_series.shift(2).fillna(temp_series)
        df["Forecast_Temp_Lag_24H"] = temp_series.shift(48).fillna(temp_series)
        df["Forecast_Temp_Lag_3H"] = temp_series.shift(6).fillna(temp_series)
        df["Forecast_Temp_Lag_12H"] = temp_series.shift(24).fillna(temp_series)
        df["Forecast_Temp_Lag_48H"] = temp_series.shift(96).fillna(temp_series)
        df["Forecast_Temp_RollingMean_6H"] = temp_series.rolling(window=12, min_periods=1).mean()
        df["Forecast_Temp_RollingStd_24H"] = (
            temp_series.rolling(window=48, min_periods=2).std().fillna(0.0)
        )

    if humidity_col in df.columns:
        humidity_series = pd.to_numeric(df[humidity_col], errors="coerce")
        df["Forecast_Humidity_Lag_1H"] = humidity_series.shift(2).fillna(humidity_series)
        df["Forecast_Humidity_Lag_24H"] = humidity_series.shift(48).fillna(humidity_series)
        df["Forecast_Humidity_RollingMean_6H"] = humidity_series.rolling(window=12, min_periods=1).mean()

    wind_col = "Forecast_WindSpeed(m/s)"
    if wind_col in df.columns:
        wind_series = pd.to_numeric(df[wind_col], errors="coerce")
        df["Forecast_Wind_Lag_1H"] = wind_series.shift(2).fillna(wind_series)

    rain_col = "Forecast_Rainfall(mm)"
    if rain_col in df.columns:
        rain_series = pd.to_numeric(df[rain_col], errors="coerce")
        df["Forecast_Rainfall_RollingSum_6H"] = rain_series.rolling(window=12, min_periods=1).sum()

    if "Real_Used_Volume" in df.columns:
        target_series = pd.to_numeric(df["Real_Used_Volume"], errors="coerce")
        lag_steps = {
            "Real_Used_Volume_Lag_1H": 2,
            "Real_Used_Volume_Lag_2H": 4,
            "Real_Used_Volume_Lag_4H": 8,
            "Real_Used_Volume_Lag_12H": 24,
            "Real_Used_Volume_Lag_24H": 48,
            "Real_Used_Volume_Lag_48H": 96,
            "Real_Used_Volume_Lag_7D": 336,
        }
        for name, step in lag_steps.items():
            df[name] = target_series.shift(step)

        # Use shifted target for rolling statistics so row t never uses target[t].
        target_hist = target_series.shift(1)
        df["Real_Used_Volume_RollingMean_4H"] = target_hist.rolling(window=8, min_periods=1).mean()
        df["Real_Used_Volume_RollingMean_24H"] = target_hist.rolling(window=48, min_periods=1).mean()
        df["Real_Used_Volume_RollingStd_24H"] = (
            target_hist.rolling(window=48, min_periods=2).std().fillna(0.0)
        )
        df["Real_Used_Volume_RollingMax_24H"] = target_hist.rolling(window=48, min_periods=1).max()

    dates = df["Datetime"].dt.date
    location_series = df.get("Plant_Area", pd.Series(["Tokyo"] * len(df)))
    df["Is_School_Break"] = [1 if is_school_break(d) else 0 for d in dates]
    df["Is_Major_Event"] = [
        1 if is_major_event(d, loc) else 0
        for d, loc in zip(dates, location_series)
    ]

    drop_cols = ["Day_of_Week"] + DROP_COLS
    if not keep_datetime:
        drop_cols = ["Datetime"] + drop_cols

    df = df.drop(columns=drop_cols, errors="ignore")
    log.debug("build_features done: output rows=%d cols=%d", len(df), len(df.columns))
    return df
