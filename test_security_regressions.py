"""Security regression tests for hardening changes.

Covers:
- Global exception sanitization (no raw internal exception leakage)
- POC surface reduction for removed JWT user CRUD endpoints
"""

import pytest

import app as app_module
from app import app as flask_app
from backend.controllers import user_controller as auth_routes_module


@pytest.fixture(scope="module")
def client():
    """Flask test client with DB readiness guard disabled for API tests."""
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    with flask_app.test_client() as test_client:
        yield test_client


def test_global_500_is_sanitized(client, monkeypatch):
    """Unhandled exceptions should return a generic message with trace id."""
    endpoint_name = "api.user.health_check"
    original_view = flask_app.view_functions[endpoint_name]

    def _boom():
        raise RuntimeError("DB password leaked: super-secret")

    monkeypatch.setitem(flask_app.view_functions, endpoint_name, _boom)

    response = client.get("/api/health")

    # Restore manually so failures in this test don't affect later tests.
    flask_app.view_functions[endpoint_name] = original_view

    assert response.status_code == 500
    payload = response.get_json()
    assert payload["error"] == "Internal Server Error"
    assert payload["message"] == "An unexpected server error occurred."
    assert payload.get("trace_id")

    body_text = response.get_data(as_text=True)
    assert "super-secret" not in body_text
    assert "DB password leaked" not in body_text


def test_global_500_can_include_details_when_flag_enabled(client, monkeypatch):
    """ERROR_INCLUDE_DETAILS=true should expose actionable debug details."""
    endpoint_name = "api.user.health_check"
    original_view = flask_app.view_functions[endpoint_name]

    def _boom():
        raise RuntimeError("intentional-debug-error")

    monkeypatch.setenv("ERROR_INCLUDE_DETAILS", "true")
    monkeypatch.setitem(flask_app.view_functions, endpoint_name, _boom)

    response = client.get("/api/health")

    flask_app.view_functions[endpoint_name] = original_view

    assert response.status_code == 500
    payload = response.get_json()
    assert payload["error"] == "Internal Server Error"
    assert payload["exception_type"] == "RuntimeError"
    assert payload["exception_message"] == "intentional-debug-error"
    assert payload.get("traceback")


def test_non_api_500_prefers_html_response(client, monkeypatch):
    """Browser-like requests should receive HTML on non-API 500 errors."""
    endpoint_name = "index"
    original_view = flask_app.view_functions[endpoint_name]

    def _boom():
        raise RuntimeError("page exploded")

    monkeypatch.setenv("ERROR_INCLUDE_DETAILS", "true")
    monkeypatch.setitem(flask_app.view_functions, endpoint_name, _boom)

    response = client.get("/", headers={"Accept": "text/html"})

    flask_app.view_functions[endpoint_name] = original_view

    assert response.status_code == 500
    assert "text/html" in (response.content_type or "")
    body = response.get_data(as_text=True)
    assert "trace_id" in body
    assert "page exploded" in body


def test_removed_user_profile_endpoint_returns_404(client):
    """POC removed JWT user CRUD; /api/users/<id> should not be routable."""
    response = client.get("/api/users/2")
    assert response.status_code == 404


def test_removed_user_update_endpoint_returns_404(client):
    """POC removed JWT user CRUD update endpoint."""
    response = client.put("/api/users/2", json={"username": "hacked"})
    assert response.status_code == 404
