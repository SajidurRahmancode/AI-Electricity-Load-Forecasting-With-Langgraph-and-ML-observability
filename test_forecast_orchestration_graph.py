"""Tests for LangGraph-based forecast orchestration wrapper."""

from pathlib import Path

import joblib
import numpy as np
import pytest

import backend.services.forecast_orchestration_graph as orchestration_module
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
        "model_type": "GradientBoosting",
        "region": "tokyo",
        "trained_at": "2026-04-01T00:00:00",
    }
    joblib.dump(artifact, path)


def _make_service(tmp_path: Path) -> ElectricityModelService:
    model_path = tmp_path / "electricity_model_gb.pkl"
    _write_model_artifact(model_path)
    return ElectricityModelService(pkl_path=str(model_path))


def _sample_weather_day(temp: float = 22.0, humidity: float = 64.0):
    return {
        "forecast_temp": temp,
        "forecast_humidity": humidity,
        "forecast_cloud": 4.0,
        "forecast_solar": 4.3,
        "forecast_rain": 0.2,
        "_temp_min": temp - 4.0,
        "_temp_max": temp + 4.0,
    }


def test_graph_run_returns_contract_with_minimal_orchestration_trace(tmp_path):
    svc = _make_service(tmp_path)
    graph = ForecastOrchestrationGraph(service=svc)

    state = graph.run(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        extra_kwargs={"daily_features": [_sample_weather_day()]},
    )

    out = state["pipeline_response"]
    assert out["success"] is True
    assert out["location"] == "Tokyo"
    assert "orchestration_trace" in out
    assert "trace_id" in out["orchestration_trace"]
    assert "route_decision" not in out["orchestration_trace"]
    assert "node_traces" not in out["orchestration_trace"]


def test_minimal_trace_without_observability_service(tmp_path):
    svc = _make_service(tmp_path)
    graph = ForecastOrchestrationGraph(service=svc)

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
    assert out["orchestration_trace"]["trace_id"] == ""


def test_init_fails_when_langgraph_unavailable(tmp_path, monkeypatch):
    svc = _make_service(tmp_path)
    monkeypatch.setattr(orchestration_module, "StateGraph", None)
    monkeypatch.setattr(orchestration_module, "END", None)
    monkeypatch.setattr(
        orchestration_module,
        "_LANGGRAPH_IMPORT_ERROR",
        ModuleNotFoundError("langgraph"),
    )

    with pytest.raises(RuntimeError, match="LangGraph is required"):
        orchestration_module.ForecastOrchestrationGraph(service=svc)


def test_service_entrypoint_raises_when_langgraph_unavailable(tmp_path, monkeypatch):
    svc = _make_service(tmp_path)

    class _BrokenGraph:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("LangGraph is required for orchestration and no fallback is configured")

    monkeypatch.setattr(orchestration_module, "ForecastOrchestrationGraph", _BrokenGraph)

    with pytest.raises(RuntimeError, match="LangGraph is required"):
        svc.predict_for_weather_orchestrated(
            location="Tokyo",
            days=1,
            forecast_temp=20.0,
            forecast_humidity=65.0,
            season="Spring",
            daily_features=[_sample_weather_day()],
        )


def test_artifact_missing_still_returns_minimal_trace_contract(tmp_path):
    missing_model_path = tmp_path / "missing_model.pkl"
    svc = ElectricityModelService(pkl_path=str(missing_model_path))
    graph = ForecastOrchestrationGraph(service=svc)

    state = graph.run(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        extra_kwargs={"daily_features": [_sample_weather_day()]},
    )

    out = state["pipeline_response"]
    assert "orchestration_trace" in out
    assert "trace_id" in out["orchestration_trace"]
    assert "route_decision" not in out["orchestration_trace"]


def test_service_orchestrated_entrypoint_returns_trace(tmp_path):
    svc = _make_service(tmp_path)
    out = svc.predict_for_weather_orchestrated(
        location="Tokyo",
        days=1,
        forecast_temp=20.0,
        forecast_humidity=65.0,
        season="Spring",
        daily_features=[_sample_weather_day()],
    )

    assert out["success"] is True
    assert "orchestration_trace" in out
