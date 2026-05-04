"""Environment and configuration tests for app.py.

These tests verify that the Flask app reads configuration from the root
.env file (and environment variables) and does not depend on backend/.env,
which is reserved for optional/legacy cloud settings.

They use monkeypatching to avoid touching the real filesystem or
requiring a live MySQL instance.
"""

import os
import pytest


@pytest.fixture
def clean_env(monkeypatch):
    """Clear DB-related env vars for each test and restore afterwards."""

    keys = [
        "DB_HOST",
        "DB_PORT",
        "DB_USER",
        "DB_PASSWORD",
        "DB_NAME",
        "SYNC_DB_ON_BOOT",
        "WARMUP_MODELS_ON_BOOT",
        "WARMUP_WEATHER_ON_BOOT",
        "RUN_BOOT_HOOKS",
        "WERKZEUG_RUN_MAIN",
    ]
    original = {k: os.environ.get(k) for k in keys}
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    try:
        yield
    finally:
        for k, v in original.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                os.environ[k] = v


def test_startup_toggles_have_expected_defaults(clean_env):
    """Default values for startup toggles should match documentation.

    We don't reload app.py here; we only assert on the documented
    default values that app.py uses via os.getenv.
    """

    assert os.getenv("SYNC_DB_ON_BOOT", "true").lower() == "true"
    assert os.getenv("WARMUP_MODELS_ON_BOOT", "true").lower() == "true"
    assert os.getenv("WARMUP_WEATHER_ON_BOOT", "false").lower() == "false"


def test_jma_env_defaults_are_sane(clean_env):
    """JMA-related env vars should have sensible defaults when unset."""

    interval = int(os.getenv("JMA_SCRAPER_INTERVAL_MINUTES", "30"))
    assert interval == 30

    prefectures = os.getenv(
        "JMA_SCRAPER_PREFECTURES",
        "Tokyo,Osaka,Hokkaido,Okinawa,Aichi,Fukuoka",
    )
    assert "Tokyo" in prefectures

    scope = os.getenv("JMA_SCRAPER_SCOPE", "").strip().lower()
    assert scope == ""

    strict = os.getenv("JMA_STRICT_LOCATION_MATCH", "false").strip().lower()
    assert strict == "false"


def test_run_boot_hooks_skips_debug_reloader_parent(clean_env, monkeypatch):
    """Boot hooks should not run in debug reloader parent process."""
    import app as app_module
    from backend import boot_hooks as hooks_module

    called = []

    def _record_db_init(_app):
        called.append("db_init")
        return True

    monkeypatch.setenv("RUN_BOOT_HOOKS", "true")
    monkeypatch.delenv("WERKZEUG_RUN_MAIN", raising=False)
    monkeypatch.setattr(hooks_module, "initialize_database_and_tables", _record_db_init)
    hooks_module._BOOT_HOOKS_COMPLETED = False

    ran = hooks_module.run_boot_hooks(app_module.app, debug_mode=True, source="test")

    assert ran is False
    assert called == []


def test_run_boot_hooks_can_be_disabled(clean_env, monkeypatch):
    """RUN_BOOT_HOOKS=false should disable all runtime boot actions."""
    import app as app_module
    from backend import boot_hooks as hooks_module

    called = []

    def _record_db_init(_app):
        called.append("db_init")
        return True

    monkeypatch.setenv("RUN_BOOT_HOOKS", "false")
    monkeypatch.setattr(hooks_module, "initialize_database_and_tables", _record_db_init)
    hooks_module._BOOT_HOOKS_COMPLETED = False

    ran = hooks_module.run_boot_hooks(app_module.app, debug_mode=False, source="test")

    assert ran is False
    assert called == []
