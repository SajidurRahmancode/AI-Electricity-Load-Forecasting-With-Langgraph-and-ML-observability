"""Route tests for orchestrated electricity forecasting endpoints."""

import json

import pytest

import app as app_module
from app import app as flask_app
from backend.infrastructure import jma_weather_features as jma_module
from backend import controllers as routes_module


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        yield client


class _DummyElectricityModel:
    def __init__(self):
        self.direct_calls = 0
        self.orchestrated_calls = 0

    def is_available(self) -> bool:
        return True

    def predict_for_weather(self, **kwargs):
        self.direct_calls += 1
        return {
            "success": True,
            "location": kwargs.get("location", "Tokyo"),
            "prediction_days": kwargs.get("days", 1),
            "predicted_avg_mw": 1000.0,
            "predicted_peak_mw": 1200.0,
            "predicted_low_mw": 800.0,
            "confidence_level": "High",
            "prediction": "direct",
            "model_info": {"model_type": "RandomForest"},
        }

    def predict_for_weather_orchestrated(self, **kwargs):
        self.orchestrated_calls += 1
        return {
            "success": True,
            "location": kwargs.get("location", "Tokyo"),
            "prediction_days": kwargs.get("days", 1),
            "predicted_avg_mw": 1001.0,
            "predicted_peak_mw": 1201.0,
            "predicted_low_mw": 801.0,
            "confidence_level": "High",
            "prediction": "orchestrated",
            "model_info": {"model_type": "RandomForest"},
            "orchestration_trace": {
                "route_decision": "full_model",
                "node_traces": [],
                "jma_source": "request_or_upstream",
                "jma_retry_count": 0,
                "trace_id": "test-trace",
            },
        }


class _DummyWebSocketService:
    def __init__(self):
        self.started = 0

    def start_workflow(self, workflow_type, params):
        self.started += 1
        return "wf-orch-123"

    def broadcast_error(self, workflow_id, error):
        return None


def _disable_jma_live(monkeypatch):
    monkeypatch.setattr(
        jma_module,
        "resolve_jma_daily_forecasts",
        lambda **kwargs: {
            "_weather_source": "jma_live",
            "day_features": [],
            "fallback_features": {},
        },
    )


def test_orchestrated_endpoint_always_uses_graph_path(client, monkeypatch):
    model = _DummyElectricityModel()
    ws = _DummyWebSocketService()

    monkeypatch.setattr(routes_module, "_get_primary_electricity_model", lambda: model)
    monkeypatch.setattr(routes_module, "websocket_service", ws)
    _disable_jma_live(monkeypatch)

    resp = client.post(
        "/api/forecast/electricity-orchestrated",
        data=json.dumps({"location": "Tokyo", "days": 2}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["method"] == "electricity_model_rf_primary_orchestrated"
    assert model.orchestrated_calls == 1
    assert model.direct_calls == 0
    assert payload.get("workflow_id") == "wf-orch-123"


def test_flag_routes_forecast_alias_through_orchestrated(client, monkeypatch):
    model = _DummyElectricityModel()
    ws = _DummyWebSocketService()

    monkeypatch.setattr(routes_module, "_get_primary_electricity_model", lambda: model)
    monkeypatch.setattr(routes_module, "websocket_service", ws)
    monkeypatch.setenv("USE_LANGGRAPH_ORCHESTRATION", "true")
    _disable_jma_live(monkeypatch)

    resp = client.post(
        "/api/forecast/electricity",
        data=json.dumps({"location": "Tokyo", "days": 1}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["method"] == "electricity_model_rf_primary_orchestrated"
    assert model.orchestrated_calls == 1
    assert model.direct_calls == 0


def test_weather_predict_endpoint_remains_direct(client, monkeypatch):
    model = _DummyElectricityModel()

    monkeypatch.setattr(routes_module, "_get_primary_electricity_model", lambda: model)
    monkeypatch.setenv("USE_LANGGRAPH_ORCHESTRATION", "true")
    _disable_jma_live(monkeypatch)

    resp = client.post(
        "/api/weather/predict-electricity",
        data=json.dumps({"location": "Tokyo", "days": 1}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["method"] == "electricity_model_rf_primary"
    assert model.direct_calls == 1
    assert model.orchestrated_calls == 0
