"""Phase 2/3 forecast alias and legacy /api/weather/* tests.

This module focuses on ensuring that the new /api/forecast/* endpoints
behave as expected and that selected /api/weather/* endpoints continue
working as thin aliases during the transition period.

All external AI and heavy services are stubbed so tests run quickly
under the flasking_py311 environment without Groq or Gemini.
"""

import json
import pytest

import app as app_module
from app import app as flask_app
from backend import controllers as routes_module


@pytest.fixture(scope="module")
def client():
    """Flask test client with DB guard disabled and a fake user session."""
    flask_app.config["TESTING"] = True

    # Bypass the /api/* DB readiness guard for these integration tests.
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    with flask_app.test_client() as client:
        # Simulate an authenticated user for @require_auth routes.
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        yield client


# --------------------- /api/forecast/* vs /api/weather/* --------------------


def test_weather_and_forecast_langgraph_aliases(client, monkeypatch):
    """Ensure /api/weather/predict-langgraph and /api/forecast/predict-langgraph
    both delegate to the same underlying handler behaviour.
    """

    class _DummyWeatherService:
        def predict_weather_with_langgraph(self, location, timeframe):
            return {
                "success": True,
                "location": location,
                "prediction_days": timeframe,
                "method": "langgraph_stub",
            }

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    payload = {"location": "Tokyo", "timeframe": 3}

    # Legacy weather endpoint
    resp_weather = client.post(
        "/api/weather/predict-langgraph",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp_weather.status_code == 200
    data_weather = resp_weather.get_json()

    # New forecast endpoint
    resp_forecast = client.post(
        "/api/forecast/predict-langgraph",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp_forecast.status_code == 200
    data_forecast = resp_forecast.get_json()

    # Basic structural parity between alias routes
    for key in ("success", "location", "prediction_days", "method"):
        assert data_weather.get(key) == data_forecast.get(key)


def test_weather_and_forecast_ensemble_aliases(client, monkeypatch):
    """Ensure /api/weather/predict-ensemble and /api/forecast/predict-ensemble
    expose compatible JSON structures when ensemble is stubbed.
    """

    class _DummyWeatherService:
        def predict_weather_ensemble(self, location, prediction_days, season, enable_multiquery):
            return {
                "success": True,
                "location": location,
                "prediction_days": prediction_days,
                "season": season,
                "enable_multiquery": enable_multiquery,
                "method": "ensemble_stub",
            }

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    payload = {"location": "Tokyo", "days": 3, "season": "Winter", "enable_multiquery": True}

    # Legacy weather endpoint
    resp_weather = client.post(
        "/api/weather/predict-ensemble",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp_weather.status_code == 200
    data_weather = resp_weather.get_json()

    # New forecast endpoint
    resp_forecast = client.post(
        "/api/forecast/predict-ensemble",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp_forecast.status_code == 200
    data_forecast = resp_forecast.get_json()

    # Basic structural parity
    for key in ("success", "location", "prediction_days", "method"):
        assert data_weather.get(key) == data_forecast.get(key)
