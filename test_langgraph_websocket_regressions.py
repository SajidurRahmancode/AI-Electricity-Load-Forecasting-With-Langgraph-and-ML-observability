"""Regression tests for LangGraph websocket prediction route.

Covers:
- Route contract and workflow_id forwarding
- Validation and service-unavailable paths
- Signature mismatch regression path
- Socket.IO transport events for workflow and agent status
"""

import json

import pytest

import app as app_module
from app import app as flask_app
from backend import controllers as routes_module


@pytest.fixture(scope="module")
def client():
    """Authenticated Flask test client with DB guard bypassed."""
    flask_app.config["TESTING"] = True
    flask_app.config["WTF_CSRF_ENABLED"] = False
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        yield client


def test_langgraph_websocket_route_forwards_workflow_id(client, monkeypatch):
    """Route should create workflow_id and pass it through wrapper call."""
    observed = {"workflow_id": None}

    class _DummyWsService:
        def start_workflow(self, workflow_type, params):
            assert workflow_type == "weather_prediction"
            assert params["location"] == "Tokyo"
            assert params["prediction_days"] == 3
            return "wf-test-123"

    class _DummyWeatherService:
        def predict_weather_with_langgraph(self, location="Tokyo", prediction_days=3, workflow_id=None):
            observed["workflow_id"] = workflow_id
            return {
                "success": True,
                "prediction": "ok",
                "location": location,
                "prediction_days": prediction_days,
            }

    monkeypatch.setattr(routes_module, "websocket_service", _DummyWsService())
    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    resp = client.post(
        "/api/weather/predict-langgraph-websocket",
        data=json.dumps({"location": "Tokyo", "timeframe": 3}),
        content_type="application/json",
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["workflow_id"] == "wf-test-123"
    assert payload["websocket_enabled"] is True
    assert observed["workflow_id"] == "wf-test-123"


def test_langgraph_websocket_route_rejects_invalid_timeframe(client):
    """Timeframe validation should reject out-of-range values."""
    resp = client.post(
        "/api/weather/predict-langgraph-websocket",
        data=json.dumps({"location": "Tokyo", "timeframe": 99}),
        content_type="application/json",
    )

    assert resp.status_code == 400
    payload = resp.get_json()
    assert payload["success"] is False
    assert "Timeframe" in payload["error"]


def test_langgraph_websocket_route_service_unavailable(client, monkeypatch):
    """Route should return 503 when weather service cannot be initialized."""
    monkeypatch.setattr(routes_module, "get_weather_service", lambda: None)

    resp = client.post(
        "/api/weather/predict-langgraph-websocket",
        data=json.dumps({"location": "Tokyo", "timeframe": 3}),
        content_type="application/json",
    )

    assert resp.status_code == 503
    payload = resp.get_json()
    assert payload["success"] is False
    assert payload["error_type"] == "service_unavailable"


def test_langgraph_websocket_route_signature_mismatch_returns_server_error(client, monkeypatch):
    """Regression guard: wrapper signature mismatch should not crash silently."""

    class _DummyWsService:
        def start_workflow(self, workflow_type, params):
            return "wf-test-legacy"

    class _LegacyWeatherService:
        # No workflow_id kwarg on purpose.
        def predict_weather_with_langgraph(self, location="Tokyo", prediction_days=3):
            return {"success": True}

    monkeypatch.setattr(routes_module, "websocket_service", _DummyWsService())
    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _LegacyWeatherService())

    resp = client.post(
        "/api/weather/predict-langgraph-websocket",
        data=json.dumps({"location": "Tokyo", "timeframe": 3}),
        content_type="application/json",
    )

    assert resp.status_code == 500
    payload = resp.get_json()
    assert payload["success"] is False
    assert payload["error_type"] == "server_error"
    assert "workflow_id" in payload["error"]


def test_langgraph_websocket_route_emits_workflow_and_agent_events(client, monkeypatch):
    """Full transport test: route should emit workflow_status and agent_status events."""
    ws_service = routes_module.websocket_service
    if ws_service is None or ws_service.socketio is None:
        pytest.skip("SocketIO service is not initialized for this test environment")

    class _DummyWeatherService:
        def predict_weather_with_langgraph(self, location="Tokyo", prediction_days=3, workflow_id=None):
            ws_service.update_agent_status(
                agent_id=f"{workflow_id}_data_collection",
                status="running",
                progress=0.4,
                message="collecting data",
                data={"location": location},
            )
            ws_service.update_agent_status(
                agent_id=f"{workflow_id}_data_collection",
                status="completed",
                progress=1.0,
                message="done",
                data={"location": location},
            )
            return {
                "success": True,
                "prediction": "ok",
                "location": location,
                "prediction_days": prediction_days,
            }

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    socket_client = ws_service.socketio.test_client(flask_app, flask_test_client=client)
    try:
        resp = client.post(
            "/api/weather/predict-langgraph-websocket",
            data=json.dumps({"location": "Tokyo", "timeframe": 3}),
            content_type="application/json",
        )
        assert resp.status_code == 200

        events = socket_client.get_received()
        event_names = {event.get("name") for event in events}

        assert "workflow_status" in event_names
        assert "agent_status" in event_names
    finally:
        socket_client.disconnect()
