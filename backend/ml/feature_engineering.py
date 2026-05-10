"""Feature engineering utilities for electricity load forecasting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from backend.ml.event_detector import is_major_event
from backend.infrastructure.holiday_calendar import is_school_break

log = logging.getLogger(__name__)


# Forward-forecast feature set (Simplified to Tier A only for LangGraph POC)
FORWARD_FORECAST_FEATURES = [
    # Cyclical features
    "hour", "hour_sin", "hour_cos",
    "month", "month_sin", "month_cos",
    # Calendar features
    "day_of_week_num", "Is_Weekend", "Is_Holiday", "Is_School_Break",
    # Weather features
    "Forecast_Temperature(°C)", "Forecast_Humidity(%)", "Forecast_CloudCover(0-10)",
    "Season",
]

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
    Simplified to only use time, calendar, and base weather features (stateless).
    """
    log.debug("build_features called: rows=%d cols=%d keep_datetime=%s", len(df), len(df.columns), keep_datetime)
    
    df = df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)
    
    # Extract cyclical features for hour and month
    df["hour"] = df["Datetime"].dt.hour
    df["minute"] = df["Datetime"].dt.minute
    df["month"] = df["Datetime"].dt.month
    df["day_of_month"] = df["Datetime"].dt.day
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    dow_map = {
        "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
        "Friday": 4, "Saturday": 5, "Sunday": 6,
    }
    df["day_of_week_num"] = df["Day_of_Week"].map(dow_map)
    df["net_capacity"] = df["Gen_Capacity(MW)"] - df["Planned_Outage(MW)"]

    dates = df["Datetime"].dt.date
    location_series = df.get("Plant_Area", pd.Series(["Tokyo"] * len(df)))
    df["Is_School_Break"] = [1 if is_school_break(d) else 0 for d in dates]
    df["Is_Major_Event"] = [
        1 if is_major_event(d, loc) else 0
        for d, loc in zip(dates, location_series)
    ]

    # Weather lag/rolling features (30-minute granularity).
    df["Forecast_Temp_Lag_3H"] = df["Forecast_Temperature(°C)"].shift(6)
    df["Forecast_Temp_Lag_12H"] = df["Forecast_Temperature(°C)"].shift(24)
    df["Forecast_Temp_Lag_48H"] = df["Forecast_Temperature(°C)"].shift(96)
    df["Forecast_Humidity_Lag_24H"] = df["Forecast_Humidity(%)"].shift(48)
    df["Forecast_Wind_Lag_1H"] = df["Forecast_WindSpeed(m/s)"].shift(2)
    df["Forecast_Temp_RollingMean_6H"] = (
        df["Forecast_Temperature(°C)"].shift(1).rolling(window=12, min_periods=1).mean()
    )
    df["Forecast_Rainfall_RollingSum_6H"] = (
        df["Forecast_Rainfall(mm)"].shift(1).rolling(window=12, min_periods=1).sum()
    )

    # Target lag/rolling features use only historical values (causal windows).
    if "Real_Used_Volume" in df.columns:
        target_hist = df["Real_Used_Volume"].shift(1)
        df["Real_Used_Volume_Lag_7D"] = df["Real_Used_Volume"].shift(336)
        df["Real_Used_Volume_RollingMean_4H"] = target_hist.rolling(window=8, min_periods=1).mean()
        df["Real_Used_Volume_RollingMean_24H"] = target_hist.rolling(window=48, min_periods=1).mean()
        df["Real_Used_Volume_RollingStd_24H"] = target_hist.rolling(window=48, min_periods=1).std()

    drop_cols = ["Day_of_Week"] + DROP_COLS
    if not keep_datetime:
        drop_cols = ["Datetime"] + drop_cols
        
    df = df.drop(columns=drop_cols, errors="ignore")
    log.debug("build_features done: output rows=%d cols=%d", len(df), len(df.columns))
    return df
