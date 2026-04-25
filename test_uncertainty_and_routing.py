"""Tests for regional routing helpers and exogenous feature engineering."""

from pathlib import Path

from backend.ml.feature_engineering import build_features
from backend.ml.model_registry import normalize_region_slug, resolve_quantile_pack_path, resolve_regional_model_path


def test_region_slug_normalization():
    assert normalize_region_slug("Tokyo") == "tokyo"
    assert normalize_region_slug("Osaka-Kansai") == "osaka_kansai"
    assert normalize_region_slug("") == "default"


def test_quantile_pack_path_resolution():
    model_path = "data/electricity_load_model_tokyo.pkl"
    quantile_path = resolve_quantile_pack_path(model_path)
    assert quantile_path.endswith("electricity_load_model_tokyo_quantiles.pkl")


def test_regional_model_path_falls_back_to_default():
    default_model = "data/electricity_model_rf.pkl"
    resolved = resolve_regional_model_path(default_model, "UnknownRegion")
    assert Path(resolved).name in {"electricity_model_rf.pkl", "electricity_model_rf_unknownregion.pkl"}


def test_build_features_adds_exogenous_columns():
    import pandas as pd

    raw = pd.DataFrame(
        {
            "Datetime": [
                "2026-01-01 00:00:00",
                "2026-01-01 00:30:00",
                "2026-01-01 01:00:00",
            ],
            "Plant_Area": ["Tokyo", "Tokyo", "Tokyo"],
            "Plant_Type": ["Hydropower", "Hydropower", "Hydropower"],
            "Plant_Number": [1, 1, 1],
            "Gen_Capacity(MW)": [200, 200, 200],
            "Planned_Outage(MW)": [0, 0, 0],
            "BELNDER_Forecast_Volume": [1100, 1100, 1100],
            "Bidding_Volume": [1080, 1080, 1080],
            "Real_Buying_Volume": [1090, 1090, 1090],
            "Real_Used_Volume": [1110, 1120, 1130],
            "Forecast_Temperature(Â°C)": [10.0, 10.5, 11.0],
            "Forecast_Humidity(%)": [55.0, 56.0, 57.0],
            "Forecast_Solar(kWh/mÂ²/day)": [2.0, 2.1, 2.2],
            "Forecast_WindSpeed(m/s)": [3.0, 3.1, 3.2],
            "Forecast_Rainfall(mm)": [0.0, 0.1, 0.0],
            "Forecast_CloudCover(0-10)": [4.0, 5.0, 5.0],
            "Weather_Variability_Index": [0.0, 0.1, 0.0],
            "Day_of_Week": ["Thursday", "Thursday", "Thursday"],
            "Is_Holiday": [1, 1, 1],
            "Holiday_Name": ["New Year", "New Year", "New Year"],
            "Is_Weekend": [0, 0, 0],
            "Season": ["Winter", "Winter", "Winter"],
            "User_Amount": [18000, 18050, 18100],
            "Non_Renewable_Supply_URL": [None, None, None],
            "Plant_Volume": [839520, 839520, 839520],
            "Actual_Temperature(°C)": [9.0, 9.5, 10.0],
            "Actual_Humidity(%)": [54.0, 55.0, 56.0],
            "Actual_Solar(kWh/m²/day)": [1.9, 2.0, 2.1],
            "Actual_WindSpeed(m/s)": [2.9, 3.0, 3.1],
            "Actual_Rainfall(mm)": [0.0, 0.1, 0.0],
            "Actual_CloudCover(0-10)": [4.0, 5.0, 5.0],
        }
    )

    features = build_features(raw, keep_datetime=True)
    assert "Forecast_Temp_Lag_1H" in features.columns
    assert "Forecast_Temp_Lag_24H" in features.columns
    assert "Forecast_Humidity_Lag_1H" in features.columns
    assert "Is_School_Break" in features.columns
    assert "Is_Major_Event" in features.columns
