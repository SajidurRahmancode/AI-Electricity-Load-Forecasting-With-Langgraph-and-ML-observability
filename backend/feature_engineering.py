"""Feature engineering utilities for electricity load forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.event_detector import is_major_event
from backend.holiday_calendar import is_school_break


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
    """Extract and enrich predictive features from raw half-hourly rows."""

    df = df.copy()

    df["Datetime"] = pd.to_datetime(df["Datetime"])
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

    if humidity_col in df.columns:
        humidity_series = pd.to_numeric(df[humidity_col], errors="coerce")
        df["Forecast_Humidity_Lag_1H"] = humidity_series.shift(2).fillna(humidity_series)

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
    return df
