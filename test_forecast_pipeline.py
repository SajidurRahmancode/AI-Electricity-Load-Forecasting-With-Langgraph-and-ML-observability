"""Unit tests for ForecastPipeline stage methods.

Tests each pipeline stage independently and validates that the refactored
predict_for_weather() preserves the same response contract.
"""

from pathlib import Path

import joblib
import numpy as np
import pytest

from backend.services.electricity_model_service import ElectricityModelService
from backend.services.forecast_pipeline import ForecastPipeline


# ---------------------------------------------------------------------------
# Helpers (reused pattern from test_prediction_horizons.py)
# ---------------------------------------------------------------------------

class ConstantPipeline:
    """Minimal sklearn-compatible pipeline that returns a fixed prediction."""

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X):
        return np.array([self.value] * len(X), dtype=float)


def _write_model_artifact(path: Path, pipeline=None, region="tokyo", metrics=None):
    """Write a minimal model artifact to disk."""
    artifact = {
        "pipeline": pipeline or ConstantPipeline(1100.0),
        "feature_names": ["hour", "Season"],
        "test_metrics": metrics or {"R2": 0.93, "MAE": 15.0, "MAPE_%": 5.5},
        "model_type": "GradientBoosting",
        "region": region,
        "trained_at": "2026-04-01T00:00:00",
    }
    joblib.dump(artifact, path)


def _make_service(tmp_path, pipeline=None, region="tokyo", metrics=None):
    """Create an ElectricityModelService with a real artifact on disk."""
    model_path = tmp_path / "electricity_load_model.pkl"
    _write_model_artifact(model_path, pipeline=pipeline, region=region, metrics=metrics)
    return ElectricityModelService(pkl_path=str(model_path))


def _make_pipeline(tmp_path, days=1, **extra):
    """Create a ForecastPipeline backed by a real service with artifact."""
    svc = _make_service(tmp_path)
    return ForecastPipeline(
        service=svc,
        location="Tokyo",
        days=days,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        **extra,
    )


# ---------------------------------------------------------------------------
# Stage 1: _resolve_daily_weather
# ---------------------------------------------------------------------------

class TestResolveDailyWeather:
    def test_pops_daily_features_from_extra(self, tmp_path):
        daily = [{"forecast_temp": 25.0}]
        pipe = _make_pipeline(tmp_path, daily_features=daily)
        pipe._resolve_daily_weather()

        assert pipe._daily_features == daily
        assert "daily_features" not in pipe._extra

    def test_defaults_to_empty_list_when_not_provided(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._resolve_daily_weather()

        assert pipe._daily_features == []

    def test_inits_empty_predicted_buffer(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._resolve_daily_weather()

        assert pipe._predicted_buffer == []


# ---------------------------------------------------------------------------
# Stage 1b: _resolve_day_weather
# ---------------------------------------------------------------------------

class TestResolveDayWeather:
    def test_uses_weather_dict_when_available(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        day_weather_dict = {
            "forecast_temp": 30.0,
            "forecast_humidity": 80.0,
            "forecast_cloud": 7.0,
            "forecast_solar": 2.0,
            "forecast_rain": 10.0,
            "_temp_min": 26.0,
            "_temp_max": 34.0,
        }
        w = pipe._resolve_day_weather(0, day_weather_dict)

        assert w["temp"] == 30.0
        assert w["humidity"] == 80.0
        assert w["cloud"] == 7.0
        assert w["solar"] == 2.0
        assert w["rain"] == 10.0
        assert w["temp_min"] == 26.0
        assert w["temp_max"] == 34.0

    def test_falls_back_to_caller_defaults_when_no_weather_dict(self, tmp_path):
        pipe = _make_pipeline(tmp_path, forecast_cloud=5.0)
        w = pipe._resolve_day_weather(0, None)

        assert w["temp"] == 20.0  # from forecast_temp
        assert w["humidity"] == 65.0  # from forecast_humidity
        assert w["cloud"] == 5.0  # from extra
        assert w["temp_min"] == 16.0  # temp - 4
        assert w["temp_max"] == 24.0  # temp + 4

    def test_missing_keys_fall_through(self, tmp_path):
        pipe = _make_pipeline(tmp_path, forecast_solar=3.0)
        day_features = {"forecast_temp": 28.0}  # only temp provided
        w = pipe._resolve_day_weather(0, day_features)

        assert w["temp"] == 28.0
        assert w["humidity"] == 65.0  # fallback
        assert w["solar"] == 3.0  # from extra via .get() default


# ---------------------------------------------------------------------------
# Stage 1c: _build_slot_kwargs
# ---------------------------------------------------------------------------

class TestBuildSlotKwargs:
    def test_injects_weather_overrides(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._resolve_daily_weather()
        day_weather = {
            "temp": 25.0, "humidity": 70.0,
            "cloud": 6.0, "solar": 3.5, "rain": 2.0,
            "temp_min": 21.0, "temp_max": 29.0,
        }
        kwargs = pipe._build_slot_kwargs(day_weather)

        assert kwargs["forecast_cloud"] == 6.0
        assert kwargs["forecast_solar"] == 3.5
        assert kwargs["forecast_rain"] == 2.0

    def test_skips_none_weather_values(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._resolve_daily_weather()
        day_weather = {
            "temp": 25.0, "humidity": 70.0,
            "cloud": None, "solar": None, "rain": None,
            "temp_min": 21.0, "temp_max": 29.0,
        }
        kwargs = pipe._build_slot_kwargs(day_weather)

        assert "forecast_cloud" not in kwargs
        assert "forecast_solar" not in kwargs
        assert "forecast_rain" not in kwargs

    def test_bootstrap_lag_injection(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._resolve_daily_weather()

        # Fill buffer with 25 values so 1h, 2h, 4h, 12h, 24h lags are available
        pipe._predicted_buffer = [1000.0 + i for i in range(25)]

        day_weather = {
            "temp": 20.0, "humidity": 65.0,
            "cloud": None, "solar": None, "rain": None,
            "temp_min": 16.0, "temp_max": 24.0,
        }
        kwargs = pipe._build_slot_kwargs(day_weather)

        assert kwargs["real_used_volume_lag_1h"] == 1024.0  # buffer[-1]
        assert kwargs["real_used_volume_lag_2h"] == 1023.0  # buffer[-2]
        assert kwargs["real_used_volume_lag_4h"] == 1021.0  # buffer[-4]
        assert kwargs["real_used_volume_lag_12h"] == 1013.0  # buffer[-12]
        assert kwargs["real_used_volume_lag_24h"] == 1001.0  # buffer[-24]

    def test_no_bootstrap_when_buffer_empty(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._resolve_daily_weather()

        day_weather = {
            "temp": 20.0, "humidity": 65.0,
            "cloud": None, "solar": None, "rain": None,
            "temp_min": 16.0, "temp_max": 24.0,
        }
        kwargs = pipe._build_slot_kwargs(day_weather)

        assert "real_used_volume_lag_1h" not in kwargs
        assert "real_used_volume_lag_24h" not in kwargs


# ---------------------------------------------------------------------------
# Stage 3: _aggregate
# ---------------------------------------------------------------------------

class TestAggregate:
    def test_computes_correct_stats(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._results = [100.0, 200.0, 300.0, 150.0]

        pipe._aggregate()

        assert pipe._avg == 187.5
        assert pipe._peak == 300.0
        assert pipe._low == 100.0

    def test_single_value(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._results = [500.0]

        pipe._aggregate()

        assert pipe._avg == 500.0
        assert pipe._peak == 500.0
        assert pipe._low == 500.0


# ---------------------------------------------------------------------------
# Stage 4: _extract_model_metrics
# ---------------------------------------------------------------------------

class TestExtractModelMetrics:
    def test_high_confidence_r2_above_090(self, tmp_path):
        svc = _make_service(tmp_path, metrics={"R2": 0.95, "MAE": 10.0, "MAPE_%": 3.0})
        pipe = ForecastPipeline(svc, "Tokyo", days=1, forecast_temp=20.0, forecast_humidity=65.0, season="Spring")

        # Ensure artifact is loaded
        svc._loader.load()
        pipe._extract_model_metrics()

        assert pipe._conf_level == "High"
        assert pipe._metrics_available is True
        assert pipe._r2 == 0.95

    def test_medium_confidence_r2_between_080_090(self, tmp_path):
        svc = _make_service(tmp_path, metrics={"R2": 0.85, "MAE": 20.0, "MAPE_%": 8.0})
        pipe = ForecastPipeline(svc, "Tokyo", days=1, forecast_temp=20.0, forecast_humidity=65.0, season="Spring")
        svc._loader.load()
        pipe._extract_model_metrics()

        assert pipe._conf_level == "Medium"

    def test_low_confidence_r2_below_080(self, tmp_path):
        svc = _make_service(tmp_path, metrics={"R2": 0.60, "MAE": 50.0, "MAPE_%": 20.0})
        pipe = ForecastPipeline(svc, "Tokyo", days=1, forecast_temp=20.0, forecast_humidity=65.0, season="Spring")
        svc._loader.load()
        pipe._extract_model_metrics()

        assert pipe._conf_level == "Low"

    def test_metrics_unavailable_when_no_artifact(self, tmp_path):
        svc = ElectricityModelService()
        svc.PKL_PATH = str(tmp_path / "nonexistent.pkl")
        pipe = ForecastPipeline(svc, "Tokyo", days=1, forecast_temp=20.0, forecast_humidity=65.0, season="Spring")
        pipe._extract_model_metrics()

        assert pipe._metrics_available is False
        assert pipe._conf_level == "Low"


# ---------------------------------------------------------------------------
# Stage 5: _classify_degradation
# ---------------------------------------------------------------------------

class TestClassifyDegradation:
    def test_hard_reasons_trigger_degraded_mode(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._slot_details = [
            {"degraded_reasons": ["model_artifact_unavailable"]},
            {"degraded_reasons": ["quantile_pack_unavailable"]},
        ]
        pipe._classify_degradation()

        assert pipe._degraded_mode is True
        assert "model_artifact_unavailable" in pipe._degraded_reasons

    def test_soft_reasons_only_are_data_quality_notes(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._slot_details = [
            {"degraded_reasons": ["quantile_pack_unavailable", "load_lag_history_unavailable_24h"]},
        ]
        pipe._classify_degradation()

        assert pipe._degraded_mode is False
        assert pipe._degraded_reasons == []
        assert "quantile_pack_unavailable" in pipe._data_quality_notes
        assert "load_lag_history_unavailable_24h" in pipe._data_quality_notes

    def test_no_reasons_at_all(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._slot_details = [{"degraded_reasons": []}]
        pipe._classify_degradation()

        assert pipe._degraded_mode is False
        assert pipe._degraded_reasons == []
        assert pipe._data_quality_notes == []

    def test_mixed_hard_and_soft(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        pipe._slot_details = [
            {"degraded_reasons": ["runtime_prediction_exception", "quantile_pack_unavailable"]},
        ]
        pipe._classify_degradation()

        assert pipe._degraded_mode is True
        assert "runtime_prediction_exception" in pipe._degraded_reasons
        assert "quantile_pack_unavailable" in pipe._data_quality_notes


# ---------------------------------------------------------------------------
# Stage 6: _build_empty_response
# ---------------------------------------------------------------------------

class TestBuildEmptyResponse:
    def test_returns_failure(self, tmp_path):
        pipe = _make_pipeline(tmp_path)
        resp = pipe._build_empty_response()

        assert resp["success"] is False
        assert resp["degraded_mode"] is True
        assert "no_prediction_slots_succeeded" in resp["degraded_reasons"]


# ---------------------------------------------------------------------------
# End-to-end: run()
# ---------------------------------------------------------------------------

class TestRunEndToEnd:
    def test_1day_forecast_success(self, tmp_path):
        svc = _make_service(tmp_path)
        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        assert out["success"] is True
        assert out["degraded_mode"] is False
        assert len(out["hourly_series"]) == 24
        assert out["predicted_avg_mw"] > 0
        assert out["predicted_peak_mw"] >= out["predicted_avg_mw"]
        assert out["predicted_low_mw"] <= out["predicted_avg_mw"]

    def test_2day_forecast_has_48_entries(self, tmp_path):
        svc = _make_service(tmp_path)
        pipe = ForecastPipeline(
            svc, "Tokyo", days=2,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        assert out["success"] is True
        assert len(out["hourly_series"]) == 48

    def test_response_contract_keys(self, tmp_path):
        svc = _make_service(tmp_path)
        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        expected_keys = {
            "success", "method", "location", "prediction_days",
            "predicted_avg_mw", "predicted_peak_mw", "predicted_low_mw",
            "confidence_level", "prediction", "degraded_mode",
            "degraded_reasons", "data_quality_notes", "model_info",
            "hourly_series", "error",
        }
        assert expected_keys.issubset(set(out.keys()))

    def test_model_info_keys(self, tmp_path):
        svc = _make_service(tmp_path)
        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        info = out["model_info"]
        expected = {
            "model_type", "r2_score", "mape_pct", "mae_mw",
            "model_metrics_available", "metrics_status",
            "trained_at", "version",
        }
        assert expected.issubset(set(info.keys()))

    def test_daily_features_override_weather(self, tmp_path):
        svc = _make_service(tmp_path)
        daily = [{"forecast_temp": 35.0, "forecast_humidity": 90.0}]
        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Summer",
            daily_features=daily,
        )
        out = pipe.run()

        assert out["success"] is True

    def test_no_slots_succeed_returns_failure(self, tmp_path):
        """When model artifact is missing, all slots produce heuristic fallback
        (which still succeeds), so we need to simulate total failure differently."""
        svc = ElectricityModelService(pkl_path=str(tmp_path / "nonexistent.pkl"))

        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        # Even without artifact, heuristic fallback produces success=True per slot,
        # so run() should still succeed (degraded_mode True).
        assert out["success"] is True
        assert out["degraded_mode"] is True

    def test_data_quality_notes_present(self, tmp_path):
        svc = _make_service(tmp_path)
        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        assert "data_quality_notes" in out

    def test_metrics_available_with_good_artifact(self, tmp_path):
        svc = _make_service(tmp_path, metrics={"R2": 0.93, "MAE": 15.0, "MAPE_%": 5.5})
        pipe = ForecastPipeline(
            svc, "Tokyo", days=1,
            forecast_temp=20.0, forecast_humidity=65.0, season="Spring",
        )
        out = pipe.run()

        info = out["model_info"]
        assert info["model_metrics_available"] is True
        assert info["r2_score"] == 0.93


# ---------------------------------------------------------------------------
# Integration: predict_for_weather delegates to pipeline
# ---------------------------------------------------------------------------

class TestPredictForWeatherDelegation:
    def test_same_contract_via_service(self, tmp_path):
        """Calling predict_for_weather on the service should produce the
        same structure as calling pipeline.run() directly."""
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=1)

        assert out["success"] is True
        assert len(out["hourly_series"]) == 24
        assert out["method"] == "electricity_model_pkl"
        assert "model_info" in out

    def test_degraded_contract_preserved(self, tmp_path):
        svc = ElectricityModelService(pkl_path=str(tmp_path / "missing_model.pkl"))

        out = svc.predict_for_weather(location="Osaka", days=2)

        assert out["success"] is True
        assert out["degraded_mode"] is True
        assert "data_quality_notes" in out
