"""Tests for degraded fallback response contract in electricity model service."""

from pathlib import Path

import joblib
import numpy as np
import pytest

from backend.services.electricity_model_service import ElectricityModelService


@pytest.fixture(autouse=True)
def _disable_diurnal_correction():
    """Disable diurnal correction so exact prediction values are testable."""
    from backend import diurnal_profile as dp
    dp.reset_cache()
    orig = dp._DEFAULT_PROFILE_PATH
    dp._DEFAULT_PROFILE_PATH = "__nonexistent_diurnal_profile__.json"
    yield
    dp.reset_cache()
    dp._DEFAULT_PROFILE_PATH = orig


class ConstantPipeline:
    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, x):
        return np.array([self.value] * len(x), dtype=float)


def test_predict_returns_degraded_success_when_model_missing(tmp_path):
    svc = ElectricityModelService()
    svc.PKL_PATH = str(tmp_path / "missing_model.pkl")

    out = svc.predict(
        location="Tokyo",
        datetime_str="2026-04-01T12:00:00",
        day_of_week="Wednesday",
        forecast_temp=22.0,
    )

    assert out["success"] is True
    assert out["degraded_mode"] is True
    assert "model_artifact_unavailable" in out["degraded_reasons"]
    assert out["fallback_policy"] == "deterministic_heuristic_load_estimate"
    assert out["predicted_load_mw"] is not None


def test_predict_marks_degraded_when_quantile_pack_missing(tmp_path):
    model_path = tmp_path / "electricity_load_model.pkl"

    artifact = {
        "pipeline": ConstantPipeline(1200.0),
        "feature_names": ["hour", "Season"],
        "test_metrics": {"R2": 0.92, "MAE": 18.0, "MAPE_%": 6.0},
        "model_type": "GradientBoosting",
        "region": "tokyo",
        "trained_at": "2026-04-01T00:00:00",
    }
    joblib.dump(artifact, model_path)

    svc = ElectricityModelService()
    svc.PKL_PATH = str(model_path)

    out = svc.predict(
        location="Tokyo",
        datetime_str="2026-04-01T12:00:00",
        day_of_week="Wednesday",
    )

    assert out["success"] is True
    assert out["predicted_load_mw"] == 1200.0
    assert out["degraded_mode"] is True
    assert "quantile_pack_unavailable" in out["degraded_reasons"]
    assert out["uncertainty_band"]["method"] == "mape_band_fallback"


def test_predict_for_weather_propagates_degraded_contract(tmp_path):
    svc = ElectricityModelService()
    svc.PKL_PATH = str(tmp_path / "missing_model.pkl")

    out = svc.predict_for_weather(location="Osaka", days=2)

    assert out["success"] is True
    assert out["degraded_mode"] is True
    assert out["degraded_reasons"]
    assert out["model_info"]["model_type"] == "heuristic_fallback"
    assert out["model_info"]["r2_score"] is None
    assert out["model_info"]["mape_pct"] is None
    assert out["model_info"]["mae_mw"] is None
    assert out["model_info"]["model_metrics_available"] is False
    assert out["model_info"]["metrics_status"] == "unavailable"
