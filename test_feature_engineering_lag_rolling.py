"""Feature engineering regression tests for lag/rolling accuracy features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.ml.feature_engineering import build_features


def _sample_frame(rows: int = 420) -> pd.DataFrame:
    dt_index = pd.date_range("2025-01-01", periods=rows, freq="30min")
    dow = dt_index.day_name()
    target = np.linspace(900.0, 1300.0, rows)

    return pd.DataFrame(
        {
            "Datetime": dt_index,
            "Day_of_Week": dow,
            "Season": ["Winter"] * rows,
            "Gen_Capacity(MW)": [200.0] * rows,
            "Planned_Outage(MW)": [0.0] * rows,
            "Forecast_Temperature(°C)": np.linspace(5.0, 15.0, rows),
            "Forecast_Humidity(%)": np.linspace(55.0, 75.0, rows),
            "Forecast_WindSpeed(m/s)": np.linspace(2.0, 8.0, rows),
            "Forecast_Rainfall(mm)": np.linspace(0.0, 5.0, rows),
            "Forecast_CloudCover(0-10)": np.linspace(1.0, 8.0, rows),
            "Weather_Variability_Index": [0.3] * rows,
            "Is_Holiday": [0] * rows,
            "Is_Weekend": [0] * rows,
            "User_Amount": [18000] * rows,
            "Real_Used_Volume": target,
        }
    )


def test_build_features_adds_new_lag_and_rolling_columns():
    df = _sample_frame()
    out = build_features(df, keep_datetime=True)

    expected_cols = {
        "Forecast_Temp_Lag_3H",
        "Forecast_Temp_Lag_12H",
        "Forecast_Temp_Lag_48H",
        "Forecast_Humidity_Lag_24H",
        "Forecast_Wind_Lag_1H",
        "Forecast_Temp_RollingMean_6H",
        "Forecast_Rainfall_RollingSum_6H",
        "Real_Used_Volume_Lag_7D",
        "Real_Used_Volume_RollingMean_24H",
        "Real_Used_Volume_RollingStd_24H",
    }
    assert expected_cols.issubset(set(out.columns))


def test_target_rolling_features_are_causal_not_using_current_target():
    df = _sample_frame(rows=80)
    out = build_features(df, keep_datetime=True)

    idx = 20
    expected_hist = df["Real_Used_Volume"].iloc[max(0, idx - 8):idx]
    observed = out.loc[idx, "Real_Used_Volume_RollingMean_4H"]

    assert np.isclose(observed, expected_hist.mean(), atol=1e-9)
    assert not np.isclose(observed, df["Real_Used_Volume"].iloc[max(0, idx - 7): idx + 1].mean(), atol=1e-9)


def test_long_horizon_load_lag_matches_7d_shift():
    df = _sample_frame(rows=420)
    out = build_features(df, keep_datetime=True)

    idx = 400
    assert np.isclose(
        out.loc[idx, "Real_Used_Volume_Lag_7D"],
        df.loc[idx - 336, "Real_Used_Volume"],
        atol=1e-9,
    )
