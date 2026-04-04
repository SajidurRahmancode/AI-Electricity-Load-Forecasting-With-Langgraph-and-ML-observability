"""Tests for forecast feedback-loop endpoints and business KPI metrics."""

from datetime import datetime

import pytest

import app as app_module
from app import app as flask_app
from backend import routes as routes_module
from backend.ml_observability import MLObservabilityService


@pytest.fixture(scope="module")
def client():
    """Flask test client with DB readiness guard disabled and auth session."""
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        yield client


def test_compute_forecast_health_business_metrics(tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    rows = [
        (100.0, 100.0),
        (110.0, 100.0),
        (90.0, 120.0),
        (200.0, 260.0),
        (240.0, 250.0),
    ]

    for predicted, actual in rows:
        result = obs.record_actual_load_observation(
            region="tokyo",
            predicted_load_mw=predicted,
            actual_load_mw=actual,
        )
        assert result["success"] is True

    metrics = obs.compute_forecast_health_metrics(
        region="tokyo",
        window_size=50,
        high_load_quantile=0.8,
    )

    assert metrics["available"] is True
    assert metrics["sample_count"] == 5
    assert metrics["peak_error_pct"] > 0
    assert metrics["high_load_miss_rate_pct"] >= 0
    assert metrics["under_forecast_rate_pct"] > metrics["over_forecast_rate_pct"]


def test_actual_observation_can_attach_to_latest_unmatched_prediction(tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    obs.record_load_prediction(region="osaka", predicted_load_mw=1200.0)
    submission = obs.record_actual_load_observation(region="osaka", actual_load_mw=1260.0)

    assert submission["success"] is True
    assert submission["matched_existing_prediction"] is True

    metrics = obs.compute_forecast_health_metrics(region="osaka")
    assert metrics["available"] is True
    assert metrics["sample_count"] == 1


def test_actual_observation_can_attach_by_forecast_id(tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    obs.record_load_prediction(
        region="tokyo",
        predicted_load_mw=950.0,
        forecast_id=101,
        forecast_datetime="2026-04-04T10:00:00",
        horizon_hours=24,
    )
    submission = obs.record_actual_load_observation(
        region="tokyo",
        actual_load_mw=1000.0,
        forecast_id=101,
    )

    assert submission["success"] is True
    assert submission["matched_existing_prediction"] is True
    assert submission["match_method"] == "forecast_id"


def test_forecast_actual_load_endpoint_ingests_and_returns_metrics(client, monkeypatch, tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    class _DummyForecastRecord:
        id = 42
        location = "tokyo"
        forecast_datetime = datetime(2026, 4, 4, 12, 0, 0)
        horizon_hours = 24
        predicted_load_mw = 980.0

    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_resolve_forecast_for_actual_submission",
        lambda payload, region_hint: {
            "success": True,
            "record": _DummyForecastRecord(),
            "match_method": "forecast_id",
            "matcher_inputs": {"forecast_id": 42},
        },
        raising=False,
    )
    monkeypatch.setattr(routes_module, "_get_actual_link_by_forecast_id", lambda _fid: None, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_persist_forecast_actual_link",
        lambda forecast_row, actual_load_mw, match_method, matcher_inputs: {
            "id": 7,
            "forecast_id": forecast_row.id,
            "actual_load_mw": actual_load_mw,
            "match_method": match_method,
        },
        raising=False,
    )
    monkeypatch.setattr(
        routes_module,
        "_persist_forecast_health_snapshot",
        lambda region, metrics: {"id": 123, "region": region, "sample_count": metrics.get("sample_count", 0)},
        raising=False,
    )

    resp = client.post(
        "/api/forecast/actual-load",
        json={
            "region": "tokyo",
            "forecast_id": 42,
            "actual_load_mw": 1000.0,
            "forecast_temp": 24.0,
            "forecast_humidity": 60.0,
        },
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["forecast_id"] == 42
    assert payload["match_method"] == "forecast_id"
    assert payload["submission"]["success"] is True
    assert payload["forecast_actual_link"]["id"] == 7
    assert payload["forecast_health"]["available"] is True
    assert payload["snapshot"]["id"] == 123


def test_forecast_actual_load_endpoint_requires_forecast_key(client, monkeypatch, tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)

    resp = client.post(
        "/api/forecast/actual-load",
        json={
            "region": "tokyo",
            "actual_load_mw": 1000.0,
        },
    )

    assert resp.status_code == 400
    payload = resp.get_json()
    assert payload["success"] is False
    assert "forecast_id" in payload["error"] or "composite" in payload["error"]


def test_forecast_actual_load_endpoint_requires_auth(monkeypatch, tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)

    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    with flask_app.test_client() as anonymous_client:
        resp = anonymous_client.post(
            "/api/forecast/actual-load",
            json={"region": "tokyo", "predicted_load_mw": 1000.0, "actual_load_mw": 1020.0},
        )

    assert resp.status_code == 401


def test_forecast_health_endpoint_returns_metrics_and_snapshots(client, monkeypatch, tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    obs.record_actual_load_observation(region="tokyo", predicted_load_mw=1000.0, actual_load_mw=990.0)

    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_fetch_forecast_health_snapshots",
        lambda region, limit: [
            {
                "id": 10,
                "region": "tokyo",
                "sample_count": 1,
                "captured_at": "2026-04-04T00:00:00",
            }
        ],
        raising=False,
    )

    resp = client.get("/api/forecast/health?region=tokyo&snapshot_limit=5")

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["forecast_health"]["available"] is True
    assert "status_flags" in payload
    assert "alert_thresholds" in payload
    assert "flags" in payload["status_flags"]
    assert payload["snapshot_count"] == 1
    assert payload["snapshots"][0]["id"] == 10


def test_forecast_health_endpoint_applies_alert_thresholds(client, monkeypatch, tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    # This pair creates a 100% high-load miss-rate for the selected window.
    obs.record_actual_load_observation(
        region="tokyo",
        predicted_load_mw=500.0,
        actual_load_mw=1000.0,
    )

    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)
    monkeypatch.setattr(routes_module, "_fetch_forecast_health_snapshots", lambda region, limit: [], raising=False)

    resp = client.get(
        "/api/forecast/health?region=tokyo&high_load_miss_rate_alert_pct=50"
    )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["status_flags"]["flags"]["high_load_miss_rate_alert"] is True
    assert payload["status_flags"]["has_alerts"] is True
