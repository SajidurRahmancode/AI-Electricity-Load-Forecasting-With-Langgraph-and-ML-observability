"""Security regression tests for hardening changes.

Covers:
- Global exception sanitization (no raw internal exception leakage)
- Owner/admin authorization boundaries in JWT route handlers
"""

from types import SimpleNamespace

import pytest

import app as app_module
from app import app as flask_app
from backend import controllers as routes_module
from backend.controllers import user_controller as auth_routes_module


@pytest.fixture(scope="module")
def client():
    """Flask test client with DB readiness guard disabled for API tests."""
    flask_app.config["TESTING"] = True
    app_module.IS_DB_READY = True
    app_module.DB_INIT_ERROR = None

    with flask_app.test_client() as test_client:
        yield test_client


def _unwrap_response(result):
    """Normalize Flask view return values into (response, status_code)."""
    if isinstance(result, tuple):
        response = result[0]
        status_code = result[1]
        return response, status_code
    return result, result.status_code


def test_global_500_is_sanitized(client, monkeypatch):
    """Unhandled exceptions should return a generic message with trace id."""
    endpoint_name = "api.health_check"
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
    endpoint_name = "api.health_check"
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


def test_non_owner_cannot_access_other_user_profile(monkeypatch):
    """Non-admin users must receive 403 when accessing another user profile."""
    actor = SimpleNamespace(id=1, email="student@example.com")
    monkeypatch.setattr(auth_routes_module, "_get_jwt_user", lambda: actor)

    with flask_app.test_request_context("/api/users/2", method="GET"):
        result = flask_app.view_functions["api.get_user"].__wrapped__(2)

    response, status_code = _unwrap_response(result)
    assert status_code == 403
    assert response.get_json()["message"] == "Forbidden: insufficient privileges"


def test_non_owner_cannot_update_another_user(monkeypatch):
    """Non-admin users must receive 403 when updating another user's profile."""
    actor = SimpleNamespace(id=1, email="student@example.com")
    monkeypatch.setattr(auth_routes_module, "_get_jwt_user", lambda: actor)

    with flask_app.test_request_context(
        "/api/users/2",
        method="PUT",
        json={"username": "hacked"},
    ):
        result = flask_app.view_functions["api.update_user"].__wrapped__(2)

    response, status_code = _unwrap_response(result)
    assert status_code == 403
    assert response.get_json()["message"] == "Forbidden: insufficient privileges"


def test_admin_can_access_other_user_profile(monkeypatch):
    """Admin users should pass owner/admin gate and read other users."""

    class _DummyQuery:
        def get_or_404(self, user_id):
            return SimpleNamespace(
                id=user_id,
                username="target",
                email="target@example.com",
                is_active=True,
                created_at=None,
                to_dict=lambda: {
                    "id": user_id,
                    "username": "target",
                    "email": "target@example.com",
                    "is_active": True,
                    "created_at": None,
                },
            )

    class _DummyUserModel:
        query = _DummyQuery()

    admin_actor = SimpleNamespace(id=1, email="admin@example.com")
    monkeypatch.setenv("ADMIN_EMAILS", "admin@example.com")
    monkeypatch.setattr(auth_routes_module, "_get_jwt_user", lambda: admin_actor)
    monkeypatch.setattr(auth_routes_module, "User", _DummyUserModel)

    with flask_app.test_request_context("/api/users/2", method="GET"):
        result = flask_app.view_functions["api.get_user"].__wrapped__(2)

    response, status_code = _unwrap_response(result)
    assert status_code == 200
    payload = response.get_json()
    assert payload["id"] == 2
    assert payload["email"] == "target@example.com"
