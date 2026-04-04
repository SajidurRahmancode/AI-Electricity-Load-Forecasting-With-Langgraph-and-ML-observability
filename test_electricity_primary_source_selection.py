"""Tests for env-driven primary electricity model source selection."""

from backend import routes as routes_module


class _DummyModel:
    def __init__(self, available: bool):
        self._available = bool(available)

    def is_available(self) -> bool:
        return self._available


def test_primary_source_canary_prefers_canary_when_available(monkeypatch):
    monkeypatch.setenv("ELECTRICITY_PRIMARY_SOURCE", "canary")

    canary = _DummyModel(True)
    rf = _DummyModel(True)

    monkeypatch.setattr(routes_module, "_get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(routes_module, "_get_rf_electricity_model", lambda: rf)

    selected = routes_module._get_primary_electricity_model()
    assert selected is canary


def test_primary_source_canary_falls_back_to_rf_when_canary_unavailable(monkeypatch):
    monkeypatch.setenv("ELECTRICITY_PRIMARY_SOURCE", "canary")

    canary = _DummyModel(False)
    rf = _DummyModel(True)

    monkeypatch.setattr(routes_module, "_get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(routes_module, "_get_rf_electricity_model", lambda: rf)

    selected = routes_module._get_primary_electricity_model()
    assert selected is rf


def test_primary_source_default_prefers_rf(monkeypatch):
    monkeypatch.delenv("ELECTRICITY_PRIMARY_SOURCE", raising=False)

    canary = _DummyModel(True)
    rf = _DummyModel(True)

    monkeypatch.setattr(routes_module, "_get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(routes_module, "_get_rf_electricity_model", lambda: rf)

    selected = routes_module._get_primary_electricity_model()
    assert selected is rf


def test_primary_source_canary_returns_service_when_artifact_unavailable(monkeypatch):
    monkeypatch.setenv("ELECTRICITY_PRIMARY_SOURCE", "canary")

    canary = _DummyModel(False)
    rf = _DummyModel(False)

    monkeypatch.setattr(routes_module, "_get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(routes_module, "_get_rf_electricity_model", lambda: rf)

    selected = routes_module._get_primary_electricity_model()
    assert selected is canary
