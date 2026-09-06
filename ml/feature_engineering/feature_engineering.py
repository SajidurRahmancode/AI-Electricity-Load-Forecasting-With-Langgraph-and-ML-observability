# We transform raw electricity demand data into rich mathematical features here, extracting
# cyclical time waves, calendar events, and weather indicators for our machine learning models.

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ml.data.event_detector import is_major_event
from app.backend.infrastructure.holiday_calendar import is_school_break

log = logging.getLogger(__name__)


# The exact 26-feature schema the deployed Databricks serving endpoint expects
# (verified against the working sample request in
# ml/databricks/notebooks/05_Model_Serving_Setup.py).
DATABRICKS_SERVING_FEATURES = [
    "load_lag_1h", "load_lag_24h", "load_lag_48h", "load_lag_168h",
    "load_rolling_mean_7d", "load_rolling_mean_14d", "load_rolling_mean_30d",
    "load_rolling_std_7d", "load_rolling_std_14d",
    "hour", "Is_Weekend",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos",
    "temperature", "precipitation_prob", "weather_code",
    "is_sunny", "is_cloudy", "is_rainy", "high_precip_risk",
    "temp_x_hour", "temp_x_weekend",
]


class ElectricityFeatureCalculator:
    """
    Feature calculator for the Databricks-served LightGBM model.
    Produces exactly the 26 features in DATABRICKS_SERVING_FEATURES.
    """

    def __init__(self, historical_loads: dict = None):
        """
        Initialize the feature calculator with historical load data.

        Args:
            historical_loads: Dictionary containing:
                - 'load_1h_ago': float
                - 'load_24h_ago': float
                - 'load_48h_ago': float
                - 'load_168h_ago': float (7 days ago)
                - 'loads_last_7d': list[float] (hourly values for 7 days)
                - 'loads_last_14d': list[float]
                - 'loads_last_30d': list[float]
        """
        self.historical_loads = historical_loads or {}

    def calculate_features(
        self,
        timestamp,
        temperature: float = 20.0,
        weather_code: int = 100,
        precipitation_prob: float = 20.0,
        is_weekend: int = None,
        high_precip_threshold: float = 70.0,
    ) -> dict:
        """
        Calculate the 26 features required by the deployed Databricks model.

        Args:
            timestamp: datetime object for the prediction time
            temperature: forecast temperature in degrees C
            weather_code: JMA weather code (100s=sunny, 200s=cloudy, 300s=rain)
            precipitation_prob: forecast precipitation probability (%)
            is_weekend: 1/0 override; auto-detected from timestamp when None
            high_precip_threshold: precipitation_prob (%) above which
                high_precip_risk is flagged — the real model's training
                threshold isn't documented, 70% is a reasonable estimate

        Returns:
            Dictionary with exactly the DATABRICKS_SERVING_FEATURES keys
        """
        if isinstance(timestamp, str):
            timestamp = pd.to_datetime(timestamp)

        features = {}

        # Lag features
        features['load_lag_1h'] = self.historical_loads.get('load_1h_ago', 30000.0)
        features['load_lag_24h'] = self.historical_loads.get('load_24h_ago', 28500.0)
        features['load_lag_48h'] = self.historical_loads.get('load_48h_ago', 29200.0)
        features['load_lag_168h'] = self.historical_loads.get('load_168h_ago', 27800.0)

        # Rolling window features
        loads_7d = self.historical_loads.get('loads_last_7d', [])
        loads_14d = self.historical_loads.get('loads_last_14d', [])
        loads_30d = self.historical_loads.get('loads_last_30d', [])

        features['load_rolling_mean_7d'] = float(np.mean(loads_7d)) if len(loads_7d) > 0 else 28500.0
        features['load_rolling_mean_14d'] = float(np.mean(loads_14d)) if len(loads_14d) > 0 else 28300.0
        features['load_rolling_mean_30d'] = float(np.mean(loads_30d)) if len(loads_30d) > 0 else 28000.0
        features['load_rolling_std_7d'] = float(np.std(loads_7d)) if len(loads_7d) > 0 else 2100.0
        features['load_rolling_std_14d'] = float(np.std(loads_14d)) if len(loads_14d) > 0 else 2200.0

        # Calendar features
        features['hour'] = timestamp.hour
        weekend = is_weekend if is_weekend is not None else (1 if timestamp.weekday() >= 5 else 0)
        features['Is_Weekend'] = weekend

        # Cyclical encodings
        hour_rad = 2 * np.pi * timestamp.hour / 24
        features['hour_sin'] = float(np.sin(hour_rad))
        features['hour_cos'] = float(np.cos(hour_rad))

        dow_rad = 2 * np.pi * timestamp.weekday() / 7
        features['day_of_week_sin'] = float(np.sin(dow_rad))
        features['day_of_week_cos'] = float(np.cos(dow_rad))

        month_rad = 2 * np.pi * timestamp.month / 12
        features['month_sin'] = float(np.sin(month_rad))
        features['month_cos'] = float(np.cos(month_rad))

        # Weather features
        features['temperature'] = float(temperature)
        features['precipitation_prob'] = float(precipitation_prob)
        features['weather_code'] = int(weather_code)
        features['is_sunny'] = 1 if 100 <= weather_code < 200 else 0
        features['is_cloudy'] = 1 if 200 <= weather_code < 300 else 0
        features['is_rainy'] = 1 if weather_code >= 300 else 0
        features['high_precip_risk'] = 1 if precipitation_prob >= high_precip_threshold else 0
        features['temp_x_hour'] = float(temperature) * timestamp.hour
        features['temp_x_weekend'] = float(temperature) * weekend

        return features


# Forward-forecast feature set (Simplified to Tier A only for LangGraph)
FORWARD_FORECAST_FEATURES = [
    # Cyclical features
    "hour", "hour_sin", "hour_cos",
    "month", "month_sin", "month_cos",
    # Calendar features
    "day_of_week_num", "Is_Weekend", "Is_Holiday", "Is_School_Break",
    # Weather features
    "Forecast_Temperature(°C)", "Forecast_Humidity(%)", "Forecast_CloudCover(0-10)",
    "Season",
    # Lag features
    "lag_24h_load", "lag_168h_load",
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
    # Enriches our baseline dataset with cyclical time harmonics, school breaks, and major event flags.
    log.debug("build_features called: rows=%d cols=%d keep_datetime=%s", len(df), len(df.columns), keep_datetime)
    
    df = df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)
    
    if "Real_Used_Volume" in df.columns:
        df["lag_24h_load"] = df["Real_Used_Volume"].shift(24)
        df["lag_168h_load"] = df["Real_Used_Volume"].shift(168)
    else:
        # Inference fallback: provide safe default lag values when predicting
        if "lag_24h_load" not in df.columns:
            df["lag_24h_load"] = 1100.0
        if "lag_168h_load" not in df.columns:
            df["lag_168h_load"] = 1100.0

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

    drop_cols = ["Day_of_Week"] + DROP_COLS
    if not keep_datetime:
        drop_cols = ["Datetime"] + drop_cols
        
    df = df.drop(columns=drop_cols, errors="ignore")
    log.debug("build_features done: output rows=%d cols=%d", len(df), len(df.columns))
    return df
