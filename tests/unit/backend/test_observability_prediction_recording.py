"""Forecast predictions must reach the drift windows with matchable ids.

Recording used to happen in end_trace, which runs before the controller
commits its LoadForecast rows, so no forecast_id existed and every entry was
permanently unmatchable against actual-load ingestion.
"""

from datetime import datetime, timedelta

import pytest

from app.backend.infrastructure.ml_observability import MLObservabilityService


@pytest.fixture(autouse=True)
def _no_db_writes(monkeypatch):
    """Keep these unit tests off any configured database."""
    monkeypatch.setenv("OBSERVABILITY_DB_PERSIST", "false")


@pytest.fixture
def service(tmp_path):
    return MLObservabilityService(log_file=str(tmp_path / "obs.jsonl"))


def _rows(count=3, start_id=100):
    base = datetime(2026, 12, 22, 0, 0, 0)
    return [
        {
            "forecast_id": start_id + i,
            "forecast_datetime": (base + timedelta(hours=i)).isoformat(),
            "horizon_hours": 72,
            "predicted_load_mw": 28000.0 + i,
        }
        for i in range(count)
    ]


def test_records_every_committed_row(service):
    recorded = service.record_forecast_rows(region="Tokyo", rows=_rows(3))

    assert recorded == 3
    window = service._drift_windows_by_region["tokyo"]
    assert len(window) == 3


def test_entries_carry_the_forecast_id_actuals_match_on(service):
    """Without forecast_id, ingestion always takes the new_entry path."""
    service.record_forecast_rows(region="Tokyo", rows=_rows(3))

    window = service._drift_windows_by_region["tokyo"]
    assert [e["forecast_id"] for e in window] == [100, 101, 102]
    assert all(e["forecast_datetime"] is not None for e in window)
    assert all(e["horizon_hours"] == 72 for e in window)


def test_recorded_prediction_matches_a_later_actual(service):
    """End to end: a recorded prediction is matched, not duplicated."""
    rows = _rows(1, start_id=500)
    service.record_forecast_rows(region="Tokyo", rows=rows)

    result = service.record_actual_load_observation(
        region="Tokyo",
        actual_load_mw=29000.0,
        forecast_id=500,
    )

    assert result["success"] is True
    assert result.get("match_method") != "new_entry"
    window = service._drift_windows_by_region["tokyo"]
    assert len(window) == 1, "actual should update the entry, not append a new one"
    assert window[0]["actual_load_mw"] == 29000.0
    assert window[0]["error_pct"] is not None


def test_region_uses_the_same_slug_as_actual_ingestion(service):
    from ml.models.model_registry import normalize_region_slug

    service.record_forecast_rows(region="Tokyo Area", rows=_rows(1))

    assert normalize_region_slug("Tokyo Area") in service._drift_windows_by_region


def test_rows_without_a_prediction_are_skipped(service):
    rows = _rows(2) + [{"forecast_id": 999, "forecast_datetime": None}]

    recorded = service.record_forecast_rows(region="Tokyo", rows=rows)

    assert recorded == 2


def test_empty_rows_record_nothing(service):
    assert service.record_forecast_rows(region="Tokyo", rows=[]) == 0
    assert service._drift_windows_by_region.get("tokyo") in (None, [])


def test_features_are_carried_through(service):
    rows = _rows(1)
    rows[0]["features"] = {"forecast_temp": 12.5, "load_lag_24h": 27000.0}

    service.record_forecast_rows(region="Tokyo", rows=rows)

    entry = service._drift_windows_by_region["tokyo"][0]
    assert entry["features"] == {"forecast_temp": 12.5, "load_lag_24h": 27000.0}


def test_end_trace_no_longer_records_predictions(service):
    """end_trace runs pre-commit, so it must not write to the drift window."""
    trace = service.start_trace(location="Tokyo", days=3, method="test")
    service.end_trace(
        trace,
        success=True,
        result={"predicted_avg_mw": 30000.0, "hourly_series": [{"load_mw": 1.0}]},
    )

    assert not service._drift_windows_by_region.get("tokyo")
