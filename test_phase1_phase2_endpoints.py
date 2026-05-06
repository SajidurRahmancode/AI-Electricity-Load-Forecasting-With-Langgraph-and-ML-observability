"""Phase 2 backend integration tests.

These tests exercise:
- Phase 2: Forecast-alias electricity endpoint (/api/forecast/electricity)

They run against the real Flask app but:
- Use a test client with a fake authenticated session (user_id in session)
- Bypass the DB readiness guard by forcing IS_DB_READY=True

Note: Phase 1 JMA scraper endpoints have been removed. Weather data is now
generated synthetically via backend.ml.synthetic_weather.
"""

import json
import pytest

import app as app_module
from app import app as flask_app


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


# --------------------------- Phase 2: forecast API ---------------------------


def test_forecast_electricity_endpoint(client):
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
    resp = client.post(
        "/api/forecast/electricity",
        data=json.dumps(payload),
        content_type="application/json",
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert isinstance(data, dict)
    assert data.get("success") is True
    assert data.get("method") in {
        "electricity_model_primary_orchestrated",
        "electricity_model_rf_primary_orchestrated",
    }
    assert isinstance(data.get("predicted_avg_mw"), (int, float))
    assert isinstance(data.get("predicted_peak_mw"), (int, float))
    assert isinstance(data.get("predicted_low_mw"), (int, float))
    assert data.get("predicted_peak_mw") >= data.get("predicted_low_mw")


