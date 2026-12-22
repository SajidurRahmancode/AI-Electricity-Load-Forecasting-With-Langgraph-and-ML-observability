"""Regression tests for wiring forecast output into the drift windows.

end_trace previously read a top-level ``predicted_load_mw`` that the
orchestrated pipeline never emits, so drift monitoring never saw a single
prediction.
"""

from types import SimpleNamespace

import pytest

from app.backend.infrastructure.ml_observability import MLObservabilityService


@pytest.fixture
def service(tmp_path):
    return MLObservabilityService(log_file=str(tmp_path / "obs.jsonl"))


@pytest.fixture
def trace():
    return SimpleNamespace(location="tokyo", method="electricity_langgraph_orchestration")


def _recorded(service, monkeypatch):
    calls = []
    monkeypatch.setattr(
        service, "record_load_prediction", lambda **kwargs: calls.append(kwargs)
    )
    return calls


def test_records_every_hourly_slot(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)
    result = {
        "predicted_avg_mw": 30000.0,
        "hourly_series": [
            {"datetime": "2026-12-22T00:00:00", "load_mw": 28000.0},
            {"datetime": "2026-12-22T01:00:00", "load_mw": 27500.0},
            {"datetime": "2026-12-22T02:00:00", "load_mw": 27000.0},
        ],
    }

    service._record_predictions_from_result(trace, result)

    assert len(calls) == 3
    assert [c["predicted_load_mw"] for c in calls] == [28000.0, 27500.0, 27000.0]
    # forecast_datetime must be populated so hourly actuals can be matched.
    assert [c["forecast_datetime"] for c in calls] == [
        "2026-12-22T00:00:00",
        "2026-12-22T01:00:00",
        "2026-12-22T02:00:00",
    ]
    assert all(c["region"] == "tokyo" for c in calls)


def test_falls_back_to_aggregate_when_no_series(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)

    service._record_predictions_from_result(trace, {"predicted_avg_mw": 31234.0})

    assert len(calls) == 1
    assert calls[0]["predicted_load_mw"] == 31234.0


def test_prefers_explicit_single_prediction(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)

    service._record_predictions_from_result(
        trace, {"predicted_load_mw": 999.0, "predicted_avg_mw": 31234.0}
    )

    assert len(calls) == 1
    assert calls[0]["predicted_load_mw"] == 999.0


def test_skips_slots_without_load(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)
    result = {
        "hourly_series": [
            {"datetime": "2026-12-22T00:00:00", "load_mw": 28000.0},
            {"datetime": "2026-12-22T01:00:00"},
            "not-a-dict",
        ]
    }

    service._record_predictions_from_result(trace, result)

    assert len(calls) == 1


def test_no_prediction_data_records_nothing(service, trace, monkeypatch):
    calls = _recorded(service, monkeypatch)

    service._record_predictions_from_result(trace, {"success": True})

    assert calls == []


def test_drift_window_populated_end_to_end(service, trace):
    """Without monkeypatching, the real path must fill the drift window."""
    result = {
        "hourly_series": [
            {"datetime": "2026-12-22T00:00:00", "load_mw": 28000.0},
            {"datetime": "2026-12-22T01:00:00", "load_mw": 27500.0},
        ]
    }

    service._record_predictions_from_result(trace, result)

    window = service._drift_windows_by_region.get("tokyo", [])
    assert len(window) == 2
    assert window[0]["predicted_load_mw"] == 28000.0
    assert window[0]["forecast_datetime"] is not None
