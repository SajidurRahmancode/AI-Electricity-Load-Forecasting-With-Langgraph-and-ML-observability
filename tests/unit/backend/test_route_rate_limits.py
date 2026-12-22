"""Ensures expensive forecast routes are rate limited.

Stacked @router.post decorators register independent routes and do NOT share
the `dependencies=[...]` of the decorator below them, so an alias route can
silently end up unthrottled.
"""

import pytest

from app.api_runners.run_api import app
from app.backend.infrastructure.rate_limiter import rate_limiter

RATE_LIMITED_PATHS = {
    "/api/forecast/electricity",
    "/api/forecast/electricity-orchestrated",
}


def _route_dependency_names(route):
    names = set()
    for dep in getattr(route, "dependencies", []) or []:
        call = getattr(dep, "dependency", None)
        if call is not None:
            names.add(getattr(call, "__name__", ""))
    for dep in getattr(getattr(route, "dependant", None), "dependencies", []) or []:
        call = getattr(dep, "call", None)
        if call is not None:
            names.add(getattr(call, "__name__", ""))
    return names


def _routes_for(path):
    return [r for r in app.routes if getattr(r, "path", None) == path]


@pytest.mark.parametrize("path", sorted(RATE_LIMITED_PATHS))
def test_forecast_route_is_registered(path):
    assert _routes_for(path), f"no route registered for {path}"


@pytest.mark.parametrize("path", sorted(RATE_LIMITED_PATHS))
def test_forecast_route_enforces_rate_limit(path):
    for route in _routes_for(path):
        assert "enforce_rate_limit" in _route_dependency_names(route), (
            f"{path} is not rate limited"
        )


def test_rate_limiter_blocks_after_burst():
    """The limiter itself must actually reject once the window is exhausted."""
    uid = "test-user-burst"
    allowed_count = 0
    try:
        for _ in range(500):
            allowed, _headers = rate_limiter.check(uid, "anonymous")
            if not allowed:
                break
            allowed_count += 1
            rate_limiter.release(uid)
        else:
            pytest.fail("rate limiter never rejected within 500 requests")
    finally:
        rate_limiter.release(uid)

    assert allowed_count > 0
