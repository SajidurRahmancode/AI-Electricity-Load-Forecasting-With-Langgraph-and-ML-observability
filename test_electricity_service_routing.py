"""Service-level tests for regional routing and uncertainty bands."""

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

    def predict(self, X):
        return np.array([self.value] * len(X), dtype=float)


def _write_artifact(path: Path, pred: float, region: str, mape: float = 10.0):
    artifact = {
        "pipeline": ConstantPipeline(pred),
        "feature_names": [
            "hour",
            "Season",
            "Forecast_Temp_Lag_1H",
            "Forecast_Humidity_Lag_1H",
            "Is_School_Break",
            "Is_Major_Event",
        ],
        "test_metrics": {"R2": 0.91, "MAE": 20.0, "MAPE_%": mape},
        "model_type": "GradientBoosting",
        "region": region,
        "trained_at": "2026-01-01T00:00:00",
    }
    joblib.dump(artifact, path)


def test_predict_uses_regional_artifact_when_present(tmp_path):
    default_model = tmp_path / "electricity_load_model.pkl"
    osaka_model = tmp_path / "electricity_load_model_osaka.pkl"
    _write_artifact(default_model, pred=1000.0, region="tokyo")
    _write_artifact(osaka_model, pred=1250.0, region="osaka")

    svc = ElectricityModelService()
    svc.PKL_PATH = str(default_model)

    out = svc.predict(location="Osaka", datetime_str="2026-07-01T12:00:00", day_of_week="Wednesday")

    assert out["success"] is True
    assert out["predicted_load_mw"] == 1250.0
    assert out["model_region"] == "osaka"
    assert out["model_path"].endswith("electricity_load_model_osaka.pkl")
    assert out["uncertainty_band"]["method"] == "mape_band_fallback"


def test_predict_uses_quantile_pack_when_available(tmp_path):
    default_model = tmp_path / "electricity_load_model.pkl"
    quantile_pack = tmp_path / "electricity_load_model_quantiles.pkl"
    _write_artifact(default_model, pred=1000.0, region="tokyo", mape=8.0)

    joblib.dump(
        {
            "pipelines": {
                "p10": ConstantPipeline(930.0),
                "p50": ConstantPipeline(1000.0),
                "p90": ConstantPipeline(1080.0),
            }
        },
        quantile_pack,
    )

    svc = ElectricityModelService()
    svc.PKL_PATH = str(default_model)

    out = svc.predict(location="Tokyo", datetime_str="2026-02-01T12:00:00", day_of_week="Sunday")

    assert out["success"] is True
    assert out["uncertainty_band"]["method"] == "quantile_regression"
    assert out["uncertainty_band"]["p10"] == 930.0
    assert out["uncertainty_band"]["p50"] == 1000.0
    assert out["uncertainty_band"]["p90"] == 1080.0
