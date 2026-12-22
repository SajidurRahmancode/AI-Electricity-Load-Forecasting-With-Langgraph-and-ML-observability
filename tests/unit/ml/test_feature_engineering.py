import pytest
import pandas as pd
from datetime import datetime

from ml.feature_engineering.feature_engineering import (
    DATABRICKS_SERVING_FEATURES,
    ElectricityFeatureCalculator,
    build_features,
)

def test_electricity_feature_calculator_matches_serving_schema():
    historical_loads = {
        'load_1h_ago': 31000.0,
        'load_24h_ago': 29000.0,
        'load_48h_ago': 29500.0,
        'load_168h_ago': 28000.0,
        'loads_last_7d': [29000.0, 28500.0],
        'loads_last_14d': [28300.0, 28100.0],
        'loads_last_30d': [28000.0, 27900.0],
    }

    calculator = ElectricityFeatureCalculator(historical_loads=historical_loads)
    timestamp = pd.to_datetime('2026-06-25 10:00:00')  # Thursday, 10 AM

    features = calculator.calculate_features(
        timestamp,
        temperature=27.5,
        weather_code=201,
        precipitation_prob=80.0,
    )

    # Output must exactly match the real Databricks serving contract
    assert set(features.keys()) == set(DATABRICKS_SERVING_FEATURES)

    assert features['load_lag_1h'] == 31000.0
    assert features['load_lag_24h'] == 29000.0
    assert features['hour'] == 10
    assert features['Is_Weekend'] == 0  # Thursday

    # Weather-derived features
    assert features['temperature'] == 27.5
    assert features['is_cloudy'] == 1
    assert features['is_sunny'] == 0
    assert features['is_rainy'] == 0
    assert features['high_precip_risk'] == 1  # 80% >= 70% threshold
    assert features['temp_x_hour'] == 27.5 * 10
    assert features['temp_x_weekend'] == 0.0

def test_build_features():
    df = pd.DataFrame({
        "Datetime": ["2026-06-25 10:00:00", "2026-06-25 11:00:00"],
        "Day_of_Week": ["Thursday", "Thursday"],
        "Real_Used_Volume": [30000.0, 31000.0],
        "Gen_Capacity(MW)": [40000.0, 40000.0],
        "Planned_Outage(MW)": [1000.0, 1000.0]
    })
    
    result = build_features(df, keep_datetime=False)
    
    # Check cyclical features
    assert "hour_sin" in result.columns
    assert "hour_cos" in result.columns
    assert "month_sin" in result.columns
    assert "month_cos" in result.columns
    
    # Check capacity calculation
    assert result["net_capacity"].iloc[0] == 39000.0
    
    # Check lag features (since not enough data, it should have NaNs for lag_24h_load unless filled)
    assert "lag_24h_load" in result.columns
    assert "lag_168h_load" in result.columns
    
    # Check that day of week num is correct
    assert result["day_of_week_num"].iloc[0] == 3  # Thursday
