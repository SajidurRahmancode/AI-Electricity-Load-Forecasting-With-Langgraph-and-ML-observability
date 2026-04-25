"""Tests for real-first data loading and training quality gates."""

from pathlib import Path

import pandas as pd
import pytest

from backend.ml.data_loader import load_training_dataframe
from backend.ml.data_quality_gates import assert_training_quality, evaluate_training_dataframe


def _make_base_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Datetime": [
                "2026-01-01 00:00:00",
                "2026-01-01 00:30:00",
                "2026-01-01 01:00:00",
                "2026-01-01 01:30:00",
            ],
            "Real_Used_Volume": [1000.0, 1020.0, 1010.0, 1030.0],
            "Forecast_Temperature(°C)": [10.0, 9.5, 9.0, 8.8],
            "Forecast_Humidity(%)": [50.0, 52.0, 51.0, 53.0],
            "Forecast_WindSpeed(m/s)": [3.0, 3.2, 2.8, 3.1],
            "Forecast_Rainfall(mm)": [0.0, 0.2, 0.0, 0.0],
            "Forecast_CloudCover(0-10)": [4.0, 5.0, 5.0, 4.0],
        }
    )


def test_data_loader_uses_fallback_when_real_missing():
    fallback_csv = Path("data/Generated_electricity_load_japan_past365days.csv")
    assert fallback_csv.exists()

    df, metadata = load_training_dataframe(
        fallback_csv_path=str(fallback_csv),
        real_data_path="data/nonexistent_real_labels.csv",
        allow_synthetic_fallback=True,
    )

    assert not df.empty
    assert metadata.source_type == "synthetic_fallback"
    assert metadata.used_fallback is True


def test_data_loader_raises_when_no_valid_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_training_dataframe(
            fallback_csv_path=str(tmp_path / "no_fallback.csv"),
            real_data_path=str(tmp_path / "no_real.csv"),
            allow_synthetic_fallback=False,
        )


def test_quality_gates_pass_for_valid_dataframe():
    df = _make_base_dataframe()
    result = evaluate_training_dataframe(df)
    assert result.passed is True
    assert result.failures == []


def test_quality_gates_fail_for_negative_target():
    df = _make_base_dataframe()
    df.loc[1, "Real_Used_Volume"] = -1.0

    result = evaluate_training_dataframe(df)
    assert result.passed is False
    assert any("negative load" in item.lower() for item in result.failures)


def test_assert_quality_raises_on_invalid_data():
    df = _make_base_dataframe()
    df.loc[0, "Datetime"] = "invalid-time"

    with pytest.raises(ValueError):
        assert_training_quality(df)
