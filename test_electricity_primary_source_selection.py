"""Tests for env-driven primary electricity model source selection."""

from backend.helpers import electricity_helpers as helpers_module


class _DummyModel:
    def __init__(self, available: bool):
        self._available = bool(available)

    def is_available(self) -> bool:
        return self._available


def test_primary_source_canary_prefers_canary_when_available(monkeypatch):
    monkeypatch.setenv("ELECTRICITY_PRIMARY_SOURCE", "canary")

    canary = _DummyModel(True)
    trained = _DummyModel(True)

    monkeypatch.setattr(helpers_module, "get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(helpers_module, "get_trained_electricity_model", lambda: trained)

    selected = helpers_module.get_primary_electricity_model()
    assert selected is canary


def test_primary_source_canary_falls_back_to_trained_when_canary_unavailable(monkeypatch):
    monkeypatch.setenv("ELECTRICITY_PRIMARY_SOURCE", "canary")

    canary = _DummyModel(False)
    trained = _DummyModel(True)

    monkeypatch.setattr(helpers_module, "get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(helpers_module, "get_trained_electricity_model", lambda: trained)

    selected = helpers_module.get_primary_electricity_model()
    assert selected is trained


def test_primary_source_default_prefers_trained(monkeypatch):
    monkeypatch.delenv("ELECTRICITY_PRIMARY_SOURCE", raising=False)

    canary = _DummyModel(True)
    trained = _DummyModel(True)

    monkeypatch.setattr(helpers_module, "get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(helpers_module, "get_trained_electricity_model", lambda: trained)

    selected = helpers_module.get_primary_electricity_model()
    assert selected is trained


def test_primary_source_canary_returns_service_when_artifact_unavailable(monkeypatch):
    monkeypatch.setenv("ELECTRICITY_PRIMARY_SOURCE", "canary")

    canary = _DummyModel(False)
    trained = _DummyModel(False)

    monkeypatch.setattr(helpers_module, "get_canary_electricity_model", lambda: canary)
    monkeypatch.setattr(helpers_module, "get_trained_electricity_model", lambda: trained)

    selected = helpers_module.get_primary_electricity_model()
    assert selected is canary
