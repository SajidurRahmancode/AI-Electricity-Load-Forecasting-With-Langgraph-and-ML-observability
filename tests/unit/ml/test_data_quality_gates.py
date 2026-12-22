import pytest
import pandas as pd
import numpy as np

from ml.data.data_quality_gates import assert_training_quality

def test_assert_training_quality_pass():
    df = pd.DataFrame({
        "Datetime": pd.date_range("2026-01-01", periods=100, freq="1h"),
        "Real_Used_Volume": np.random.uniform(20000, 40000, 100),
        "Forecast_Temperature(°C)": np.random.uniform(10, 30, 100)
    })
    
    result = assert_training_quality(df)
    assert result["passed"] is True
    assert result["stats"]["rows"] == 100

def test_assert_training_quality_missing_columns():
    df = pd.DataFrame({
        "Real_Used_Volume": [30000, 31000]
    })
    
    with pytest.raises(ValueError, match="Missing required column"):
        assert_training_quality(df)

def test_assert_training_quality_invalid_datetime():
    df = pd.DataFrame({
        "Datetime": ["invalid", "2026-01-01 01:00:00"],
        "Real_Used_Volume": [30000, 31000]
    })
    
    with pytest.raises(ValueError, match="Invalid Datetime values found"):
        assert_training_quality(df)

def test_assert_training_quality_gaps():
    df = pd.DataFrame({
        "Datetime": [
            "2026-01-01 00:00:00",
            "2026-01-01 01:00:00",
            "2026-01-01 05:00:00", # Gap
            "2026-01-01 06:00:00"
        ],
        "Real_Used_Volume": [30000] * 4
    })
    
    # 1 out of 3 diffs is abnormal (4 hours instead of 1), which is 33.3%, > 5% max_gap_fraction
    with pytest.raises(ValueError, match="Timestamp gaps too frequent"):
        assert_training_quality(df)

def test_assert_training_quality_negative_load():
    df = pd.DataFrame({
        "Datetime": pd.date_range("2026-01-01", periods=10, freq="1h"),
        "Real_Used_Volume": [-100.0] * 10
    })
    
    with pytest.raises(ValueError, match="Target contains negative load values"):
        assert_training_quality(df)

def test_assert_training_quality_out_of_range():
    df = pd.DataFrame({
        "Datetime": pd.date_range("2026-01-01", periods=10, freq="1h"),
        "Real_Used_Volume": [30000] * 10,
        "Forecast_Temperature(°C)": [100.0] * 10 # Well above max of 55
    })
    
    with pytest.raises(ValueError, match="Range violations exceed threshold for Forecast_Temperature\\(°C\\)"):
        assert_training_quality(df)
