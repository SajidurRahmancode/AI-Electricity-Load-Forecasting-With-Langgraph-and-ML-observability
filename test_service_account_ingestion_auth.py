"""Tests for JWT service-account auth on actual-load ingestion."""

from datetime import datetime
import time

from flask_jwt_extended import create_access_token, decode_token

import app as app_module
from app import app as flask_app
from backend import routes as routes_module
from backend.ml_observability import MLObservabilityService


class _DummyForecastRecord:
    id = 901
    location = "tokyo"
    forecast_datetime = datetime(2026, 4, 4, 12, 0, 0)
    horizon_hours = 24
    predicted_load_mw = 980.0


class _DummyAdminUser:
    id = 1
    email = "admin@example.com"


def _build_service_token(scopes):
    with flask_app.app_context():
        return create_access_token(
            identity="service:meter_ingestor",
            additional_claims={
                "token_type": "service",
                "service_name": "meter_ingestor",
                "scopes": scopes,
            },
        )


def test_actual_load_endpoint_accepts_scoped_service_token(monkeypatch, tmp_path):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_resolve_forecast_for_actual_submission",
        lambda payload, region_hint: {
            "success": True,
            "record": _DummyForecastRecord(),
            "match_method": "forecast_id",
            "matcher_inputs": {"forecast_id": _DummyForecastRecord.id},
        },
        raising=False,
    )
    monkeypatch.setattr(routes_module, "_get_actual_link_by_forecast_id", lambda _fid: None, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_persist_forecast_actual_link",
        lambda forecast_row, actual_load_mw, match_method, matcher_inputs: {
            "id": 77,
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

    token = _build_service_token(["actual-load:ingest"])
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Service-Nonce": "nonce-accept-12345",
        "X-Service-Timestamp": str(int(time.time())),
    }

    with flask_app.test_client() as client:
        resp = client.post(
            "/api/forecast/actual-load",
            json={
                "forecast_id": _DummyForecastRecord.id,
                "region": "tokyo",
                "actual_load_mw": 1000.0,
            },
            headers=headers,
        )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["forecast_id"] == _DummyForecastRecord.id
    assert payload["forecast_actual_link"]["id"] == 77


def test_actual_load_endpoint_rejects_service_token_without_scope(monkeypatch, tmp_path):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)

    token = _build_service_token(["forecast:read"])
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Service-Nonce": "nonce-noscope-12345",
        "X-Service-Timestamp": str(int(time.time())),
    }

    with flask_app.test_client() as client:
        resp = client.post(
            "/api/forecast/actual-load",
            json={
                "forecast_id": 999,
                "region": "tokyo",
                "actual_load_mw": 1000.0,
            },
            headers=headers,
        )

    assert resp.status_code == 403
    payload = resp.get_json()
    assert "required_scope" in payload
    assert payload["required_scope"] == "actual-load:ingest"


def test_actual_load_endpoint_blocks_replay_nonce(monkeypatch, tmp_path):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_resolve_forecast_for_actual_submission",
        lambda payload, region_hint: {
            "success": True,
            "record": _DummyForecastRecord(),
            "match_method": "forecast_id",
            "matcher_inputs": {"forecast_id": _DummyForecastRecord.id},
        },
        raising=False,
    )
    monkeypatch.setattr(routes_module, "_get_actual_link_by_forecast_id", lambda _fid: None, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_persist_forecast_actual_link",
        lambda forecast_row, actual_load_mw, match_method, matcher_inputs: {
            "id": 91,
            "forecast_id": forecast_row.id,
            "actual_load_mw": actual_load_mw,
            "match_method": match_method,
        },
        raising=False,
    )
    monkeypatch.setattr(
        routes_module,
        "_persist_forecast_health_snapshot",
        lambda region, metrics: {"id": 124, "region": region, "sample_count": metrics.get("sample_count", 0)},
        raising=False,
    )
    # Force deterministic in-memory replay guard behavior for this test run.
    routes_module._SERVICE_REPLAY_CACHE.clear()

    token = _build_service_token(["actual-load:ingest"])
    common_headers = {
        "Authorization": f"Bearer {token}",
        "X-Service-Nonce": "nonce-replay-12345",
        "X-Service-Timestamp": str(int(time.time())),
    }

    with flask_app.test_client() as client:
        first = client.post(
            "/api/forecast/actual-load",
            json={"forecast_id": _DummyForecastRecord.id, "region": "tokyo", "actual_load_mw": 1000.0},
            headers=common_headers,
        )
        second = client.post(
            "/api/forecast/actual-load",
            json={"forecast_id": _DummyForecastRecord.id, "region": "tokyo", "actual_load_mw": 1000.0},
            headers=common_headers,
        )

    assert first.status_code == 200
    assert second.status_code == 409
    assert "Replay" in (second.get_json() or {}).get("error", "")


def test_actual_load_endpoint_rejects_stale_service_timestamp(monkeypatch, tmp_path):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)

    token = _build_service_token(["actual-load:ingest"])
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Service-Nonce": "nonce-stale-ts-12345",
        "X-Service-Timestamp": str(int(time.time()) - 7200),
    }

    with flask_app.test_client() as client:
        resp = client.post(
            "/api/forecast/actual-load",
            json={"forecast_id": 901, "region": "tokyo", "actual_load_mw": 1000.0},
            headers=headers,
        )

    assert resp.status_code == 401
    payload = resp.get_json()
    assert payload["success"] is False
    assert "replay window" in payload["error"].lower()


def test_actual_load_endpoint_service_rate_limit(monkeypatch, tmp_path):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    monkeypatch.setattr(routes_module, "PRODUCTION_GUARDS", True, raising=False)
    monkeypatch.setattr(routes_module, "observability", obs, raising=False)
    monkeypatch.setattr(routes_module.rate_limiter, "check", lambda user_id, tier: (False, {"error": "Rate limit exceeded"}), raising=False)
    monkeypatch.setattr(routes_module.rate_limiter, "release", lambda user_id: None, raising=False)

    token = _build_service_token(["actual-load:ingest"])
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Service-Nonce": "nonce-ratelimit-12345",
        "X-Service-Timestamp": str(int(time.time())),
    }

    with flask_app.test_client() as client:
        resp = client.post(
            "/api/forecast/actual-load",
            json={"forecast_id": 901, "region": "tokyo", "actual_load_mw": 1000.0},
            headers=headers,
        )

    assert resp.status_code == 429
    payload = resp.get_json()
    assert payload["success"] is False


def test_service_principal_audit_endpoint_returns_rows_for_admin(monkeypatch):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    monkeypatch.setattr(routes_module, "_coerce_user_id", lambda value: None, raising=False)
    monkeypatch.setattr(routes_module, "_require_admin", lambda actor: None, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_read_service_principal_audit",
        lambda service_name, status_code, limit: [
            {
                "service_name": "meter_ingestor",
                "response_status": 200,
                "outcome": "ingestion_success",
                "created_at": datetime.utcnow().isoformat(),
                "details": {"forecast_id": 1},
            }
        ],
        raising=False,
    )

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        resp = client.get("/api/monitoring/service-principal-audit?service_name=meter_ingestor&limit=10")

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["count"] == 1


def test_service_principal_audit_endpoint_denies_non_admin(monkeypatch):
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True

    monkeypatch.setattr(routes_module, "_coerce_user_id", lambda value: None, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_require_admin",
        lambda actor: (routes_module.jsonify({"error": "Admin privileges are required"}), 403),
        raising=False,
    )

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 2
        resp = client.get("/api/monitoring/service-principal-audit")

    assert resp.status_code == 403
    payload = resp.get_json()
    assert payload["error"] == "Admin privileges are required"


def test_service_token_endpoint_requires_auth():
    flask_app.config["TESTING"] = True

    with flask_app.test_client() as client:
        resp = client.post(
            "/api/auth/service-token",
            json={"service_name": "meter_ingestor", "scopes": ["actual-load:ingest"]},
        )

    assert resp.status_code == 401
    payload = resp.get_json()
    assert payload["error"] == "Authentication required"


def test_service_token_endpoint_denies_non_admin(monkeypatch):
    flask_app.config["TESTING"] = True

    monkeypatch.setattr(routes_module, "_coerce_user_id", lambda value: None, raising=False)
    monkeypatch.setattr(
        routes_module,
        "_require_admin",
        lambda actor: (routes_module.jsonify({"message": "Forbidden: admin privileges required"}), 403),
        raising=False,
    )

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 2
        resp = client.post(
            "/api/auth/service-token",
            json={"service_name": "meter_ingestor", "scopes": ["actual-load:ingest"]},
        )

    assert resp.status_code == 403
    payload = resp.get_json()
    assert payload["message"] == "Forbidden: admin privileges required"


def test_service_token_endpoint_rejects_missing_service_name(monkeypatch):
    flask_app.config["TESTING"] = True

    monkeypatch.setattr(routes_module, "_coerce_user_id", lambda value: None, raising=False)
    monkeypatch.setattr(routes_module, "_require_admin", lambda actor: None, raising=False)

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        resp = client.post(
            "/api/auth/service-token",
            json={"service_name": "   ", "scopes": ["actual-load:ingest"]},
        )

    assert resp.status_code == 400
    payload = resp.get_json()
    assert payload["error"] == "service_name is required"


def test_service_token_endpoint_rejects_empty_scopes(monkeypatch):
    flask_app.config["TESTING"] = True

    monkeypatch.setattr(routes_module, "_coerce_user_id", lambda value: None, raising=False)
    monkeypatch.setattr(routes_module, "_require_admin", lambda actor: None, raising=False)

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        resp = client.post(
            "/api/auth/service-token",
            json={"service_name": "meter_ingestor", "scopes": []},
        )

    assert resp.status_code == 400
    payload = resp.get_json()
    assert payload["error"] == "At least one scope is required"


def test_service_token_endpoint_issues_token_for_admin(monkeypatch):
    flask_app.config["TESTING"] = True

    monkeypatch.setattr(routes_module, "_coerce_user_id", lambda value: 123, raising=False)
    monkeypatch.setattr(
        routes_module,
        "User",
        type("_DummyUserModel", (), {"query": type("_DummyQ", (), {"get": staticmethod(lambda _uid: type("_Actor", (), {"id": 123, "email": "admin@example.com"})())})()}),
        raising=False,
    )
    monkeypatch.setattr(routes_module, "_require_admin", lambda actor: None, raising=False)

    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
        resp = client.post(
            "/api/auth/service-token",
            json={
                "service_name": "meter_ingestor",
                "scopes": ["actual-load:ingest", "forecast:read"],
                "expires_minutes": "invalid_value",
            },
        )

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["service_name"] == "meter_ingestor"
    assert payload["scopes"] == ["actual-load:ingest", "forecast:read"]
    assert payload["expires_minutes"] == 30
    assert isinstance(payload["access_token"], str)
    assert len(payload["access_token"]) > 20

    with flask_app.app_context():
        decoded = decode_token(payload["access_token"])
    assert decoded["token_type"] == "service"
    assert decoded["service_name"] == "meter_ingestor"
    assert decoded["scopes"] == ["actual-load:ingest", "forecast:read"]
    assert decoded["issued_by_user_id"] == 123
