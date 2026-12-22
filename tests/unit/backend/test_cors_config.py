"""CORS must never pair a wildcard origin with cookie credentials."""

import importlib

import pytest


def _reload_config(monkeypatch, **env):
    for key in ('APP_ENV', 'CORS_ALLOWED_ORIGINS'):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    import app.backend.core.config as config

    return importlib.reload(config)


def test_explicit_origins_are_parsed(monkeypatch):
    config = _reload_config(
        monkeypatch,
        CORS_ALLOWED_ORIGINS='https://a.example.com, https://b.example.com/',
    )

    assert config.resolve_cors_origins() == [
        'https://a.example.com',
        'https://b.example.com',
    ]


def test_wildcard_origin_is_rejected(monkeypatch):
    config = _reload_config(monkeypatch, CORS_ALLOWED_ORIGINS='*')

    with pytest.raises(RuntimeError, match="must not contain"):
        config.resolve_cors_origins()


def test_production_requires_explicit_origins(monkeypatch):
    config = _reload_config(monkeypatch, APP_ENV='production')

    with pytest.raises(RuntimeError, match="CORS_ALLOWED_ORIGINS"):
        config.resolve_cors_origins()


def test_development_falls_back_to_localhost(monkeypatch):
    config = _reload_config(monkeypatch, APP_ENV='development')

    origins = config.resolve_cors_origins()

    assert origins == config.DEV_CORS_ORIGINS
    assert '*' not in origins
    assert all('localhost' in o or '127.0.0.1' in o for o in origins)


def test_configured_app_does_not_allow_wildcard(monkeypatch):
    """The wired-up app must not end up with allow_origins=['*']."""
    _reload_config(monkeypatch, APP_ENV='development')

    from app.api_runners.run_api import app

    cors = [m for m in app.user_middleware if 'CORS' in m.cls.__name__]
    assert cors, "CORSMiddleware not installed"

    for middleware in cors:
        origins = middleware.kwargs.get('allow_origins', [])
        if middleware.kwargs.get('allow_credentials'):
            assert '*' not in origins, (
                "wildcard origin combined with allow_credentials"
            )
