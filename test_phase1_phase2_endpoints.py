"""Phase 1 & 2 backend integration tests.

These tests exercise:
- Phase 1: JMA scraper API endpoints (/api/scraper/*)
- Phase 2: Forecast-alias electricity endpoint (/api/forecast/electricity)

They run against the real Flask app but:
- Use a test client with a fake authenticated session (user_id in session)
- Bypass the DB readiness guard by forcing IS_DB_READY=True

The JMA scraper test does not assert on the number of prefectures scraped,
so it remains robust even when the external JMA API is unreachable; the
service should still return a well-formed JSON payload.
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


# ---------------------------- Phase 1: JMA scraper ---------------------------


def test_scraper_status_endpoint(client):
    """GET /api/scraper/status returns a basic status payload."""
    resp = client.get("/api/scraper/status")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("service") == "JMAScraperService"
    assert "prefecture_count" in data


def test_scraper_run_now_basic_flow(client):
    """POST /api/scraper/run-now triggers a scrape and returns JSON.

    This test does not depend on external JMA availability; even when
    network calls fail, the endpoint should respond with a JSON summary
    (success flag, elapsed_seconds, etc.) and a 200 status code.
    """
    payload = {"prefectures": ["Tokyo"]}
    resp = client.post(
        "/api/scraper/run-now",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    # At minimum we expect a timing/summary structure.
    assert isinstance(data, dict)
    assert "elapsed_seconds" in data
    assert "prefectures_scraped" in data


def test_scraper_latest_prefecture_success_and_not_found(client, monkeypatch):
    """GET /api/scraper/latest/<prefecture> returns data or 404.

    Uses a stub JMAScraperService so we don't depend on real JMA
    availability. Verifies both happy-path and unknown-prefecture
    behaviour.
    """

    from backend import jma_scraper_service as scraper_module

    class _DummyScraper:
        def get_latest_for_prefecture(self, prefecture: str):
            if prefecture.lower() == "tokyo":
                return {
                    "prefecture": "Tokyo",
                    "timestamp": "2026-04-02T00:00:00Z",
                    "records": [],
                }
            return None

        def get_status(self):
            return {"service": "JMAScraperService", "prefecture_count": 1}

    monkeypatch.setattr(scraper_module, "get_jma_scraper", lambda: _DummyScraper())

    # Happy path: known prefecture
    resp_ok = client.get("/api/scraper/latest/Tokyo")
    assert resp_ok.status_code == 200
    data_ok = resp_ok.get_json()
    assert data_ok.get("prefecture") == "Tokyo"

    # Unknown prefecture should not crash the server; any non-2xx
    # response is acceptable as long as the route handles it.
    resp_not_found = client.get("/api/scraper/latest/UnknownPref")
    assert resp_not_found.status_code >= 400


# --------------------------- Phase 2: forecast API ---------------------------


def test_forecast_electricity_endpoint(client, monkeypatch):
    """POST /api/forecast/electricity delegates to the electricity model.

    Uses a minimal payload; the route fills in reasonable defaults and
    returns a prediction structure from the electricity model service.
    """
    payload = {
        "location": "Tokyo",
        "days": 3,
        "forecast_temp": 20.0,
        "forecast_humidity": 60.0,
        "forecast_solar": 4.0,
        "forecast_wind": 5.0,
        "forecast_rain": 2.0,
        "forecast_cloud": 4.0,
        "season": "Autumn",
        "is_holiday": 0,
        "belnder_forecast": 1100.0,
    }
    # Patch the primary electricity model helper so this test does not
    # depend on the real joblib/sklearn artifact or environment.
    class _DummyElectricityModel:
        def is_available(self) -> bool:
            return True

        def predict_for_weather(self, **kwargs):
            days = kwargs.get("days", 7)
            location = kwargs.get("location", "Tokyo")
            return {
                "success": True,
                "method": "electricity_model_pkl",
                "location": location,
                "prediction_days": days,
                "predicted_avg_mw": 1000.0,
                "predicted_peak_mw": 1200.0,
                "predicted_low_mw": 800.0,
                "confidence_level": "High",
                "prediction": "stub forecast",
                "model_info": {"model_type": "RandomForest"},
            }

    monkeypatch.setattr(routes_module, "_get_primary_electricity_model", lambda: _DummyElectricityModel())

    resp = client.post(
        "/api/forecast/electricity",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)
    assert data.get("success") is True
    assert data.get("method") == "electricity_model_rf_primary"
    assert data.get("predicted_avg_mw") == 1000.0
    assert data.get("predicted_peak_mw") == 1200.0
    assert data.get("predicted_low_mw") == 800.0


def test_weather_predict_electricity_gb_endpoint(client, monkeypatch):
    """POST /api/weather/predict-electricity-gb uses legacy GB method tag."""

    class _DummyGBModel:
        def is_available(self) -> bool:
            return True

        def predict_for_weather(self, **kwargs):
            return {
                "success": True,
                "method": "electricity_model_pkl",
                "location": kwargs.get("location", "Tokyo"),
                "prediction_days": kwargs.get("days", 1),
                "predicted_avg_mw": 900.0,
                "predicted_peak_mw": 950.0,
                "predicted_low_mw": 850.0,
                "confidence_level": "Medium",
                "prediction": "stub GB forecast",
                "model_info": {"model_type": "GradientBoosting"},
            }

    monkeypatch.setattr(routes_module, "_get_gb_electricity_model", lambda: _DummyGBModel())

    payload = {
        "location": "Tokyo",
        "horizon_hours": 48,
    }
    resp = client.post(
        "/api/weather/predict-electricity-gb",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("method") == "electricity_model_gb_legacy"
    assert data.get("prediction_days") == 2


def test_weather_rag_stats_endpoint(client, monkeypatch):
    """GET /api/weather/rag-stats returns structured service stats."""

    class _DummyRagService:
        def is_available(self) -> bool:
            return True

        def get_stats(self):
            return {
                "service": "WeatherRAGService",
                "available": True,
                "vector_store_documents": 42,
            }

    class _DummyWeatherService:
        def __init__(self):
            self.rag_service = _DummyRagService()

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    resp = client.get("/api/weather/rag-stats")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("rag_available") is True
    assert data.get("stats", {}).get("service") == "WeatherRAGService"
    assert data.get("stats", {}).get("vector_store_documents") == 42


def test_weather_predict_hybrid_endpoint(client, monkeypatch):
    """POST /api/weather/predict-hybrid returns hybrid prediction payload."""

    class _DummyWeatherService:
        def predict_weather_hybrid(self, location, timeframe, prefer_local):
            return {
                "success": True,
                "method": "hybrid_stub",
                "location": location,
                "prediction_days": timeframe,
                "prefer_local": bool(prefer_local),
                "prediction": "stub hybrid forecast",
            }

    monkeypatch.setattr(routes_module, "get_weather_service", lambda: _DummyWeatherService())

    payload = {"location": "Tokyo", "timeframe": 3, "prefer_local": True}
    resp = client.post(
        "/api/weather/predict-hybrid",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get("success") is True
    assert data.get("method") == "hybrid_stub"
    assert data.get("location") == "Tokyo"
    assert data.get("prediction_days") == 3
