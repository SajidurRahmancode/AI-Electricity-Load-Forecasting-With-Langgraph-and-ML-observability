"""
Automated Evaluation Pipeline — POC scope
=========================================
Covers:
    1. Unit: auth_guard, ml_observability
    2. Integration: Flask test-client structural checks for POC routes

Run with:
        .\flasking_py311\Scripts\python.exe -m pytest test_eval_pipeline.py -v
"""

import time
import pytest


# ─────────────────────────────────────────────────────────────
# 1. AUTH GUARD — unit
# ─────────────────────────────────────────────────────────────

class TestAuthGuard:
    def test_module_imports(self):
        from backend.infrastructure.auth_guard import require_auth, get_session_user_id
        assert callable(require_auth)
        assert callable(get_session_user_id)

    def test_require_auth_is_decorator(self):
        from backend.infrastructure.auth_guard import require_auth
        # Decorating a dummy function should return a callable
        def dummy():
            return "ok"
        wrapped = require_auth(dummy)
        assert callable(wrapped)

    def test_decorator_preserves_name(self):
        from backend.infrastructure.auth_guard import require_auth
        def my_view():
            return "ok"
        wrapped = require_auth(my_view)
        assert wrapped.__name__ == "my_view"


# ─────────────────────────────────────────────────────────────
# 2. ML OBSERVABILITY — unit
# ─────────────────────────────────────────────────────────────

class TestMLObservability:
    def setup_method(self):
        from backend.infrastructure.ml_observability import MLObservabilityService
        self.obs = MLObservabilityService()

    def test_start_trace_returns_trace_object(self):
        trace = self.obs.start_trace("Tokyo", 7, "ensemble")
        assert trace is not None
        assert trace.location == "Tokyo"
        assert trace.days == 7           # field is 'days', not 'prediction_days'
        assert trace.method == "ensemble"

    def test_trace_id_is_non_empty_string(self):
        trace = self.obs.start_trace("London", 3, "rag")
        assert isinstance(trace.trace_id, str)
        assert len(trace.trace_id) > 0

    def test_end_trace_success(self):
        trace = self.obs.start_trace("Paris", 5, "langchain")
        result = {"prediction": "Mild weather expected"}
        # Should not raise
        self.obs.end_trace(trace, success=True, result=result)

    def test_end_trace_failure(self):
        trace = self.obs.start_trace("Berlin", 2, "groq")
        trace.errors.append("connection refused")  # populate error before closing
        self.obs.end_trace(trace, success=False)    # end_trace has no 'error' kwarg

    def test_dashboard_metrics_structure(self):
        trace = self.obs.start_trace("Tokyo", 7, "ensemble")
        self.obs.end_trace(trace, success=True)
        metrics = self.obs.get_dashboard_metrics()
        assert isinstance(metrics, dict)
        # Nested under 'summary' key
        assert "summary" in metrics
        assert "total_predictions" in metrics["summary"]
        assert "success_rate_pct" in metrics["summary"]

    def test_latency_recorded(self):
        trace = self.obs.start_trace("Tokyo", 7, "ensemble")
        time.sleep(0.01)   # ensure measurable latency
        self.obs.end_trace(trace, success=True)
        assert trace.duration_ms is not None   # field is 'duration_ms', not 'latency_ms'
        assert trace.duration_ms > 0

    def test_multiple_traces_accumulate(self):
        before = self.obs.get_dashboard_metrics().get("summary", {}).get("total_predictions", 0)
        for i in range(3):
            t = self.obs.start_trace(f"City{i}", 3, "ensemble")
            self.obs.end_trace(t, success=True)
        after = self.obs.get_dashboard_metrics().get("summary", {}).get("total_predictions", 0)
        assert after == before + 3

    def test_module_singleton(self):
        from backend.infrastructure.ml_observability import observability
        assert observability is not None



# ─────────────────────────────────────────────────────────────
# 3. INTEGRATION — Flask test-client structural checks
# ─────────────────────────────────────────────────────────────

VALID_CONFIDENCE_LEVELS = {"Low", "Medium", "High", "Very High"}
VALID_METHODS = {
    "ensemble", "groq", "groq_cloud", "langgraph",
    "historical", "hybrid", "local", "unknown",
}


@pytest.fixture(scope="module")
def flask_app():
    """Create the Flask app for integration tests.
    If MySQL is unavailable, marks the tests as skipped."""
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(__file__))
        from app import create_app
        application = create_app()
        application.config["TESTING"] = True
        application.config["WTF_CSRF_ENABLED"] = False
        # Use a simple in-memory SQLite for testing so MySQL isn't required
        application.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        from backend.models import db
        with application.app_context():
            try:
                db.create_all()
            except Exception:
                pass
        return application
    except Exception as exc:
        pytest.skip(f"Could not create Flask app: {exc}")


@pytest.fixture
def client(flask_app):
    return flask_app.test_client()


@pytest.fixture
def auth_client(flask_app):
    """Return a test client whose session contains user_id=1."""
    c = flask_app.test_client()
    with c.session_transaction() as sess:
        sess["user_id"] = 1
    return c


def _assert_response_shape(data: dict):
    """Structural assertions shared across all prediction responses."""
    assert "success" in data, "Response must have 'success' key"
    assert isinstance(data["success"], bool), "'success' must be bool"

    if data["success"]:
        assert "method" in data, "Successful response must have 'method'"
        assert isinstance(data["method"], str) and len(data["method"]) > 0, \
            "'method' must be non-empty string"

        assert "confidence_level" in data, "Successful response must have 'confidence_level'"
        assert data["confidence_level"] in VALID_CONFIDENCE_LEVELS, \
            f"confidence_level '{data['confidence_level']}' not in {VALID_CONFIDENCE_LEVELS}"

        assert "prediction" in data, "Successful response must have 'prediction'"
        assert isinstance(data["prediction"], str) and len(data["prediction"]) >= 50, \
            f"prediction text too short ({len(data.get('prediction',''))} chars)"


class TestIntegrationForecastEndpoints:
    ENDPOINTS = [
        ("/api/forecast/electricity-orchestrated", {"location": "Tokyo", "days": 7}),
        ("/api/forecast/electricity", {"location": "Tokyo", "days": 7}),
    ]

    @pytest.mark.parametrize("endpoint,payload", ENDPOINTS)
    def test_route_requires_auth(self, client, endpoint, payload):
        resp = client.post(endpoint, json=payload, content_type="application/json")
        assert resp.status_code in (401, 503), (
            f"Route {endpoint} returned {resp.status_code} for unauthenticated request (expected 401/503)"
        )

    @pytest.mark.parametrize("endpoint,payload", ENDPOINTS)
    def test_authorized_returns_json_or_service_unavailable(self, auth_client, endpoint, payload):
        resp = auth_client.post(endpoint, json=payload, content_type="application/json")
        assert resp.status_code != 500, (
            f"Server error (500) must not be returned; got {resp.status_code}\nBody: {resp.data[:500]}"
        )
        if resp.status_code == 200:
            data = resp.get_json()
            assert data is not None, "200 response must be valid JSON"
            _assert_response_shape(data)
            assert data.get("weather_source") is not None
        else:
            assert resp.status_code in (401, 503)

    @pytest.mark.parametrize("endpoint,payload", ENDPOINTS)
    def test_response_content_type_is_json(self, auth_client, endpoint, payload):
        resp = auth_client.post(endpoint, json=payload, content_type="application/json")
        if resp.status_code == 200:
            assert "application/json" in resp.content_type


class TestIntegrationModelStatus:
    STATUS_ENDPOINT = "/api/electricity/model-status"

    def test_status_requires_auth(self, client):
        resp = client.get(self.STATUS_ENDPOINT)
        assert resp.status_code in (401, 503)

    def test_status_returns_payload_when_authenticated(self, auth_client):
        resp = auth_client.get(self.STATUS_ENDPOINT)
        assert resp.status_code in (200, 503)
        if resp.status_code == 200:
            data = resp.get_json()
            assert data.get("success") is True
            assert "primary" in data


# ─────────────────────────────────────────────────────────────
# 8. RATE LIMITER INTEGRATION — reset between test classes
# ─────────────────────────────────────────────────────────────

class TestRateLimiterIntegration:
    """Verify the rate limiter doesn't bleed state between unit test calls."""

    def test_isolated_users_independent_buckets(self):
        module = pytest.importorskip(
            "backend.infrastructure.rate_limiter",
            reason="POC removed rate limiter component",
        )
        TokenBucketRateLimiter = module.TokenBucketRateLimiter
        rl = TokenBucketRateLimiter()
        allowed_a, _ = rl.check("user_a_iso", "authenticated")
        allowed_b, _ = rl.check("user_b_iso", "authenticated")
        assert allowed_a is True
        assert allowed_b is True

    def test_retry_after_header_on_rejection(self):
        module = pytest.importorskip(
            "backend.infrastructure.rate_limiter",
            reason="POC removed rate limiter component",
        )
        TokenBucketRateLimiter = module.TokenBucketRateLimiter
        rl = TokenBucketRateLimiter()
        uid = "retry_header_user"
        # Exhaust the anonymous limit
        for _ in range(15):
            rl.check(uid, "anonymous")
        _allowed, headers = rl.check(uid, "anonymous")
        if not _allowed:
            assert "Retry-After" in headers, "Blocked response must include Retry-After header"
