"""Tests for primary electricity model path/candidate selection in POC mode."""

from backend.helpers import electricity_helpers as helpers_module
from backend.services import electricity_model_service as ems_module


class _DummyModel:
    def __init__(self, pkl_path: str | None = None, available: bool = True):
        self._available = bool(available)
        self.pkl_path = pkl_path

    def is_available(self) -> bool:
        return self._available


def test_primary_source_uses_first_existing_candidate(monkeypatch):
    first = helpers_module._PKL_CANDIDATES[0]
    second = helpers_module._PKL_CANDIDATES[1]

    def _is_existing(path_obj):
        return path_obj.as_posix() == first

    monkeypatch.setattr(
        helpers_module.Path,
        "exists",
        _is_existing,
    )
    monkeypatch.setattr(
        ems_module,
        "ElectricityModelService",
        lambda pkl_path=None: _DummyModel(pkl_path=pkl_path, available=True),
    )

    selected = helpers_module.get_primary_electricity_model()
    assert selected is not None
    assert selected.pkl_path == first
    assert selected.pkl_path != second


def test_primary_source_falls_to_next_existing_candidate(monkeypatch):
    first = helpers_module._PKL_CANDIDATES[0]
    second = helpers_module._PKL_CANDIDATES[1]

    def _is_existing(path_obj):
        return path_obj.as_posix() == second

    monkeypatch.setattr(
        helpers_module.Path,
        "exists",
        _is_existing,
    )
    monkeypatch.setattr(
        ems_module,
        "ElectricityModelService",
        lambda pkl_path=None: _DummyModel(pkl_path=pkl_path, available=True),
    )

    selected = helpers_module.get_primary_electricity_model()
    assert selected is not None
    assert selected.pkl_path == second
    assert selected.pkl_path != first


def test_primary_source_defaults_to_first_candidate_when_none_exist(monkeypatch):
    first = helpers_module._PKL_CANDIDATES[0]

    monkeypatch.setattr(helpers_module.Path, "exists", lambda p: False)
    monkeypatch.setattr(
        ems_module,
        "ElectricityModelService",
        lambda pkl_path=None: _DummyModel(pkl_path=pkl_path, available=False),
    )

    selected = helpers_module.get_primary_electricity_model()
    assert selected is not None
    assert selected.pkl_path == first
    assert selected.is_available() is False
