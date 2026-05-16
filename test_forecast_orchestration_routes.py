"""Route tests for orchestrated electricity forecasting endpoints."""

import json

import pytest

import app as app_module
from app import app as flask_app

from backend import controllers as routes_module
from backend.services import electricity_model_service as ems_module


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
        self.last_kwargs = {}

    def is_available(self) -> bool:
        return True

    def predict_for_weather_orchestrated(self, **kwargs):
        self.orchestrated_calls += 1
        self.last_kwargs = dict(kwargs)
        return {
            "success": True,
            "method": "electricity_model_primary_orchestrated",
            "location": kwargs.get("location", "Tokyo"),
            "prediction_days": kwargs.get("days", 1),
            "predicted_avg_mw": 1001.0,
            "predicted_peak_mw": 1201.0,
            "predicted_low_mw": 801.0,
            "confidence_level": "High",
            "prediction": "orchestrated",
            "model_info": {"model_type": "GradientBoosting"},
            "orchestration_trace": {
                "trace_id": "test-trace",
            },
        }






def test_orchestrated_endpoint_always_uses_graph_path(client, monkeypatch):
    model = _DummyElectricityModel()

    # Routes capture the helper callable at registration time; patch the model
    # class used inside that helper so resolved service becomes our dummy model.
    monkeypatch.setattr(ems_module, "ElectricityModelService", lambda pkl_path=None: model)

    resp = client.post(
        "/api/forecast/electricity-orchestrated",
        data=json.dumps({"location": "Tokyo", "days": 2}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["method"] == "electricity_model_primary_orchestrated"
    assert model.orchestrated_calls == 1
    assert model.direct_calls == 0


def test_flag_routes_forecast_alias_through_orchestrated(client, monkeypatch):
    model = _DummyElectricityModel()

    monkeypatch.setattr(ems_module, "ElectricityModelService", lambda pkl_path=None: model)
    monkeypatch.setenv("USE_LANGGRAPH_ORCHESTRATION", "true")

    resp = client.post(
        "/api/forecast/electricity",
        data=json.dumps({"location": "Tokyo", "days": 1}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["method"] == "electricity_model_primary_orchestrated"
    assert model.orchestrated_calls == 1
    assert model.direct_calls == 0


def test_horizon_hours_payload_maps_to_days(client, monkeypatch):
    model = _DummyElectricityModel()

    monkeypatch.setattr(ems_module, "ElectricityModelService", lambda pkl_path=None: model)

    resp = client.post(
        "/api/forecast/electricity-orchestrated",
        data=json.dumps({"location": "Tokyo", "horizon_hours": 48}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["prediction_days"] == 2
    assert model.last_kwargs.get("days") == 2


def test_max_days_capped_at_3(client, monkeypatch):
    """Verify that requests exceeding 3 days get capped to 3 days."""
    model = _DummyElectricityModel()

    monkeypatch.setattr(ems_module, "ElectricityModelService", lambda pkl_path=None: model)

    # Try to request 7 days directly
    resp = client.post(
        "/api/forecast/electricity-orchestrated",
        data=json.dumps({"location": "Tokyo", "days": 7}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["prediction_days"] == 3
    assert model.last_kwargs.get("days") == 3


def test_default_missing_params_is_3_days(client, monkeypatch):
    """Verify that missing horizon_hours/days defaults to 3 days."""
    model = _DummyElectricityModel()

    monkeypatch.setattr(ems_module, "ElectricityModelService", lambda pkl_path=None: model)

    resp = client.post(
        "/api/forecast/electricity-orchestrated",
        data=json.dumps({"location": "Tokyo"}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["prediction_days"] == 3
    assert model.last_kwargs.get("days") == 3


