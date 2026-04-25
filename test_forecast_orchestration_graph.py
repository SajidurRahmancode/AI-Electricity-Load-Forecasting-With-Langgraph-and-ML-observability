"""Tests for LangGraph-based forecast orchestration wrapper."""

from pathlib import Path

import joblib
import numpy as np

from backend.services.electricity_model_service import ElectricityModelService
from backend.services.forecast_orchestration_graph import ForecastOrchestrationGraph


class ConstantPipeline:
    """Minimal sklearn-compatible pipeline returning a fixed value."""

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X):
        return np.array([self.value] * len(X), dtype=float)


def _write_model_artifact(path: Path, value: float = 1100.0):
    artifact = {
        "pipeline": ConstantPipeline(value),
        "feature_names": ["hour", "Season"],
        "test_metrics": {"R2": 0.93, "MAE": 15.0, "MAPE_%": 5.5},
        "model_type": "RandomForest",
        "region": "tokyo",
        "trained_at": "2026-04-01T00:00:00",
    }
    joblib.dump(artifact, path)


def _make_service(tmp_path: Path) -> ElectricityModelService:
    model_path = tmp_path / "electricity_model_rf.pkl"
    _write_model_artifact(model_path)
    return ElectricityModelService(pkl_path=str(model_path))


def _sample_jma_day(temp: float = 22.0, humidity: float = 64.0):
    return {
        "forecast_temp": temp,
        "forecast_humidity": humidity,
        "forecast_cloud": 4.0,
        "forecast_solar": 4.3,
        "forecast_rain": 0.2,
        "_temp_min": temp - 4.0,
        "_temp_max": temp + 4.0,
    }


def test_graph_run_returns_contract_with_orchestration_trace(tmp_path):
    svc = _make_service(tmp_path)
    graph = ForecastOrchestrationGraph(service=svc)

    state = graph.run(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        extra_kwargs={"jma_daily_features": [_sample_jma_day()]},
    )

    out = state["pipeline_response"]
    assert out["success"] is True
    assert out["location"] == "Tokyo"
    assert "orchestration_trace" in out
    assert out["orchestration_trace"]["route_decision"] in {"full_model", "degraded_path"}
    assert len(out["orchestration_trace"]["node_traces"]) >= 4


def test_jma_retry_logic_retries_once_then_succeeds(tmp_path, monkeypatch):
    svc = _make_service(tmp_path)
    graph = ForecastOrchestrationGraph(service=svc)

    calls = {"count": 0}

    def _flaky_resolver(*, location, days, max_staleness_hours):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("temporary JMA failure")
        return {
            "_weather_source": "jma_live",
            "day_features": [_sample_jma_day()],
            "fallback_features": {},
        }

    monkeypatch.setattr(
        "backend.forecast_orchestration_graph.resolve_jma_daily_forecasts",
        _flaky_resolver,
    )

    state = graph.run(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        extra_kwargs={},
    )

    out = state["pipeline_response"]
    assert out["success"] is True
    assert calls["count"] == 2
    assert out["orchestration_trace"]["jma_retry_count"] == 1
    assert out["orchestration_trace"]["jma_source"] == "jma_live"


def test_route_decision_marks_degraded_when_artifact_missing(tmp_path):
    missing_model_path = tmp_path / "missing_model.pkl"
    svc = ElectricityModelService(pkl_path=str(missing_model_path))
    graph = ForecastOrchestrationGraph(service=svc)

    state = graph.run(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        extra_kwargs={"jma_daily_features": [_sample_jma_day()]},
    )

    out = state["pipeline_response"]
    assert out["orchestration_trace"]["route_decision"] == "degraded_path"


def test_service_orchestrated_entrypoint_returns_trace(tmp_path):
    svc = _make_service(tmp_path)
    out = svc.predict_for_weather_orchestrated(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        jma_daily_features=[_sample_jma_day()],
    )

    assert out["success"] is True
    assert "orchestration_trace" in out
