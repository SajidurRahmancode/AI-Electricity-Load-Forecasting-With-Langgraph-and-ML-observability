"""Regression tests for wiring forecast output into the drift windows.

end_trace previously read a top-level ``predicted_load_mw`` that the
orchestrated pipeline never emits, so drift monitoring never saw a single
prediction.
"""

from types import SimpleNamespace

import pytest

from app.backend.infrastructure.ml_observability import MLObservabilityService


@pytest.fixture(autouse=True)
def _no_db_writes(monkeypatch):
    """Keep these unit tests off any configured database."""
    monkeypatch.setenv("OBSERVABILITY_DB_PERSIST", "false")


@pytest.fixture
def service(tmp_path):
    return MLObservabilityService(log_file=str(tmp_path / "obs.jsonl"))


@pytest.fixture
def trace():
    return SimpleNamespace(location="Tokyo", method="electricity_langgraph_orchestration")


def _recorded(service, monkeypatch):
    calls = []
    monkeypatch.setattr(
        service, "record_load_prediction", lambda **kwargs: calls.append(kwargs)
    )
    return calls


def test_records_aggregate_prediction(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)
    result = {
        "predicted_avg_mw": 30000.0,
        "hourly_series": [
            {"datetime": "2026-12-22T00:00:00", "load_mw": 28000.0},
            {"datetime": "2026-12-22T01:00:00", "load_mw": 27500.0},
        ],
    }

    service._record_predictions_from_result(trace, result)

    assert len(calls) == 1
    assert calls[0]["predicted_load_mw"] == 30000.0


def test_does_not_flood_window_with_hourly_slots(service, trace):
    """72 slots per request would evict the matched predicted/actual pairs."""
    result = {
        "predicted_avg_mw": 30000.0,
        "hourly_series": [
            {"datetime": f"2026-12-22T{hour:02d}:00:00", "load_mw": 28000.0 + hour}
            for hour in range(24)
        ],
    }

    service._record_predictions_from_result(trace, result)

    window = service._drift_windows_by_region.get("tokyo", [])
    assert len(window) == 1, "one entry per forecast, not one per hourly slot"


def test_prefers_explicit_single_prediction(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)

    service._record_predictions_from_result(
        trace, {"predicted_load_mw": 999.0, "predicted_avg_mw": 31234.0}
    )

    assert len(calls) == 1
    assert calls[0]["predicted_load_mw"] == 999.0


def test_region_uses_the_same_slug_as_actual_ingestion(service, monkeypatch):
    """Predictions and actuals must land in the same drift window."""
    from ml.models.model_registry import normalize_region_slug

    calls = _recorded(service, monkeypatch)
    trace = SimpleNamespace(location="Tokyo Area", method="m")

    service._record_predictions_from_result(trace, {"predicted_avg_mw": 100.0})

    assert calls[0]["region"] == normalize_region_slug("Tokyo Area")


def test_no_prediction_data_records_nothing(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)

    service._record_predictions_from_result(trace, {"success": True})

    assert calls == []


def test_drift_window_populated_end_to_end(service, trace):
    """Without monkeypatching, the real path must fill the drift window."""
    service._record_predictions_from_result(trace, {"predicted_avg_mw": 28000.0})

    window = service._drift_windows_by_region.get("tokyo", [])
    assert len(window) == 1
    assert window[0]["predicted_load_mw"] == 28000.0
