"""Phase 3 forecast alias endpoint tests.

These tests exercise the load/forecast-focused alias routes used by the
unified frontend dashboard:
- /api/forecast/predict-ensemble
- /api/forecast/predict-langgraph
- /api/forecast/predict-multiquery-rag

They run against the real Flask app but:
- Use a test client with a fake authenticated session (user_id in session)
- Bypass the DB readiness guard by forcing IS_DB_READY=True
- Monkeypatch backend.routes to use lightweight stub services so tests do
  not depend on LM Studio, LangGraph, or real weather/RAG backends.
"""

import json
import pytest

import app as app_module
from app import app as flask_app
from backend import routes as routes_module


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


# -------------------------- /api/forecast/* aliases -------------------------


def test_forecast_predict_ensemble_alias(client, monkeypatch):
    """POST /api/forecast/predict-ensemble delegates to ensemble handler.

    We disable production guards and stub the underlying Weather service so
    the route can execute without touching rate limiters, validators, or
    external AI services.
    """

    # Turn off production guards to avoid rate limiter / validators.
    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", False, raising=False)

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
    resp = client.post(
        "/api/forecast/predict-ensemble",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("method") == "ensemble_stub"
    assert data.get("location") == "Tokyo"
    assert data.get("prediction_days") == 3


def test_forecast_predict_multiquery_rag_alias(client, monkeypatch):
    """POST /api/forecast/predict-multiquery-rag delegates to RAG handler."""

    class _DummyRagService:
        def is_available(self) -> bool:
            return True

        def multi_query_retrieval(self, location, days, season, k, lm_studio_service=None):
            return {
                "documents": [
                    {
                        "content": "Example historical pattern for testing.",
                        "doc_type": "example",
                        "source_query": "test query",
                    }
                ],
                "query_variations": ["test query"],
                "total_retrieved": 1,
                "final_count": 1,
                "deduplication": 0,
            }

    class _DummyWeatherService:
        def __init__(self):
            self.rag_service = _DummyRagService()
            self.lm_studio_service = None

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    payload = {"location": "Tokyo", "days": 3}
    resp = client.post(
        "/api/forecast/predict-multiquery-rag",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("location") == "Tokyo"
    assert data.get("days") == 3
    assert data.get("method", "").startswith("multi-query-rag-")
    assert data.get("rag_stats", {}).get("total_retrieved") == 1


def test_forecast_predict_langgraph_alias(client, monkeypatch):
    """POST /api/forecast/predict-langgraph delegates to LangGraph handler."""

    class _DummyWeatherService:
        def predict_weather_with_langgraph(self, location, timeframe):
            # Return a minimal but structurally valid result.
            return {
                "success": True,
                "location": location,
                "prediction_days": timeframe,
                "forecast_days": [
                    {"day": 1, "conditions": "Sunny", "temperature_c": 25, "humidity_percent": 40},
                    {"day": 2, "conditions": "Cloudy", "temperature_c": 22, "humidity_percent": 50},
                    {"day": 3, "conditions": "Rain", "temperature_c": 20, "humidity_percent": 70},
                ],
                # Keep prediction simple so the server-side JSON repair logic
                # can safely ignore it if parsing fails.
                "prediction": "",
            }

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    payload = {"location": "Tokyo", "timeframe": 3}
    resp = client.post(
        "/api/forecast/predict-langgraph",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("location") == "Tokyo"
    assert data.get("prediction_days") == 3
    forecast_days = data.get("forecast_days")
    assert isinstance(forecast_days, list)
    assert len(forecast_days) == 3
