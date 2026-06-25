# We transform raw electricity demand data into rich mathematical features here, extracting
# cyclical time waves, calendar events, and weather indicators for our machine learning models.

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ml.data.event_detector import is_major_event
from app.backend.infrastructure.holiday_calendar import is_school_break

log = logging.getLogger(__name__)


class ElectricityFeatureCalculator:
    """
    Production-ready feature calculator for electricity load forecasting.
    Generates all 33 time-series features required by the LightGBM model.
    
    This calculator matches the exact schema expected by the Databricks serving endpoint
    and eliminates the weather features that were removed in Version 3 of the model.
    """
    
    def __init__(self, historical_loads: dict = None):
        """
        Initialize the feature calculator with historical load data.
        
        Args:
            historical_loads: Dictionary containing:
                - 'load_1h_ago': float
                - 'load_2h_ago': float
                - 'load_24h_ago': float
                - 'load_48h_ago': float
                - 'load_168h_ago': float (7 days ago)
                - 'loads_last_3h': list[float]
                - 'loads_last_6h': list[float]
                - 'loads_last_12h': list[float]
                - 'loads_last_7d': list[float] (hourly values for 7 days)
                - 'loads_last_14d': list[float]
                - 'loads_last_30d': list[float]
        """
        self.historical_loads = historical_loads or {}
    
    def calculate_features(self, timestamp, current_load: float = None) -> dict:
        """
        Calculate all 33 features required by the production model.
        
        Args:
            timestamp: datetime object for the prediction time
            current_load: Optional current load value (not used in feature calculation)
        
        Returns:
            Dictionary with all 33 features in the exact order expected by the model
        """
        from datetime import datetime
        
        if isinstance(timestamp, str):
            timestamp = pd.to_datetime(timestamp)
        
        features = {}
        
        # 1-4: Date/time features
        features['year'] = timestamp.year
        features['month'] = timestamp.month
        features['day_of_month'] = timestamp.day
        features['hour'] = timestamp.hour
        
        # 5-9: Lag features
        features['load_lag_1h'] = self.historical_loads.get('load_1h_ago', 30000.0)
        features['load_lag_2h'] = self.historical_loads.get('load_2h_ago', 29500.0)
        features['load_lag_24h'] = self.historical_loads.get('load_24h_ago', 28500.0)
        features['load_lag_48h'] = self.historical_loads.get('load_48h_ago', 29200.0)
        features['load_lag_168h'] = self.historical_loads.get('load_168h_ago', 27800.0)
        
        # 10-14: Rolling window features
        loads_7d = self.historical_loads.get('loads_last_7d', [])
        loads_14d = self.historical_loads.get('loads_last_14d', [])
        loads_30d = self.historical_loads.get('loads_last_30d', [])
        
        features['load_rolling_mean_7d'] = float(np.mean(loads_7d)) if len(loads_7d) > 0 else 28500.0
        features['load_rolling_mean_14d'] = float(np.mean(loads_14d)) if len(loads_14d) > 0 else 28300.0
        features['load_rolling_mean_30d'] = float(np.mean(loads_30d)) if len(loads_30d) > 0 else 28000.0
        features['load_rolling_std_7d'] = float(np.std(loads_7d)) if len(loads_7d) > 0 else 2100.0
        features['load_rolling_std_14d'] = float(np.std(loads_14d)) if len(loads_14d) > 0 else 2200.0
        
        # 15: Weekend indicator
        features['Is_Weekend'] = 1 if timestamp.weekday() >= 5 else 0
        
        # 16-21: Cyclical encodings
        hour_rad = 2 * np.pi * timestamp.hour / 24
        features['hour_sin'] = float(np.sin(hour_rad))
        features['hour_cos'] = float(np.cos(hour_rad))
        
        dow_rad = 2 * np.pi * timestamp.weekday() / 7
        features['day_of_week_sin'] = float(np.sin(dow_rad))
        features['day_of_week_cos'] = float(np.cos(dow_rad))
        
        month_rad = 2 * np.pi * timestamp.month / 12
        features['month_sin'] = float(np.sin(month_rad))
        features['month_cos'] = float(np.cos(month_rad))
        
        # 22-23: Load change features
        load_1h = features['load_lag_1h']
        load_2h = features['load_lag_2h']
        load_24h = features['load_lag_24h']
        load_48h = features['load_lag_48h']
        
        features['load_change_1h'] = load_1h - load_2h if load_2h > 0 else 0.0
        features['load_change_24h'] = load_24h - load_48h if load_48h > 0 else 0.0
        
        # 24: Peak hour indicator (9-11 AM and 6-8 PM)
        features['is_peak_hour'] = 1 if timestamp.hour in [9, 10, 11, 18, 19, 20] else 0
        
        # 25-27: Interaction features
        features['load_lag_1h_x_peak'] = features['load_lag_1h'] * features['is_peak_hour']
        features['load_lag_24h_x_hour'] = features['load_lag_24h'] * timestamp.hour
        features['load_change_1h_x_peak'] = features['load_change_1h'] * features['is_peak_hour']
        
        # 28-33: Short-term rolling features
        loads_3h = self.historical_loads.get('loads_last_3h', [])
        loads_6h = self.historical_loads.get('loads_last_6h', [])
        loads_12h = self.historical_loads.get('loads_last_12h', [])
        
        features['load_rolling_mean_3h'] = float(np.mean(loads_3h)) if len(loads_3h) > 0 else 29800.0
        features['load_rolling_std_3h'] = float(np.std(loads_3h)) if len(loads_3h) > 0 else 300.0
        features['load_rolling_mean_12h'] = float(np.mean(loads_12h)) if len(loads_12h) > 0 else 29000.0
        
        if len(loads_6h) > 0:
            features['load_rolling_max_6h'] = float(np.max(loads_6h))
            features['load_rolling_min_6h'] = float(np.min(loads_6h))
            features['load_rolling_range_6h'] = features['load_rolling_max_6h'] - features['load_rolling_min_6h']
        else:
            features['load_rolling_max_6h'] = 31000.0
            features['load_rolling_min_6h'] = 28500.0
            features['load_rolling_range_6h'] = 2500.0
        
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
