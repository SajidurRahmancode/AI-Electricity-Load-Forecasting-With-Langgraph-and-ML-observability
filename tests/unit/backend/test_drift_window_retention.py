"""Drift windows retain by age, not purely by count.

A forecast records one entry per hour, so a count-only cap let a busy day
evict predictions before their actuals could arrive.
"""

from datetime import datetime, timedelta

import pytest

from app.backend.infrastructure.ml_observability import MLObservabilityService


@pytest.fixture(autouse=True)
def _no_db_writes(monkeypatch):
    monkeypatch.setenv("OBSERVABILITY_DB_PERSIST", "false")


@pytest.fixture
def service(tmp_path):
    return MLObservabilityService(log_file=str(tmp_path / "obs.jsonl"))


def test_a_busy_day_does_not_evict_recent_predictions(service):
    """Three days of hourly forecasts must all stay in the window."""
    rows = [
        {
            "forecast_id": i,
            "forecast_datetime": (datetime(2026, 12, 22) + timedelta(hours=i)).isoformat(),
            "horizon_hours": 72,
            "predicted_load_mw": 28000.0 + i,
        }
        for i in range(72)
    ]

    for _ in range(10):  # ten forecast requests
        service.record_forecast_rows(region="Tokyo", rows=rows)

    window = service._drift_windows_by_region["tokyo"]
    assert len(window) == 720, "recent predictions were evicted by a count cap"


def test_entries_older_than_retention_are_pruned(service):
    window = service._drift_windows_by_region.setdefault("tokyo", [])
    stale_ts = (datetime.now() - timedelta(days=service._drift_retention_days + 5)).isoformat()
    for i in range(5):
        window.append({"ts": stale_ts, "predicted_load_mw": 100.0 + i})

    # One fresh record triggers the prune.
    service.record_forecast_rows(
        region="Tokyo",
        rows=[{
            "forecast_id": 1,
            "forecast_datetime": datetime.now().isoformat(),
            "predicted_load_mw": 28000.0,
        }],
    )

    window = service._drift_windows_by_region["tokyo"]
    assert len(window) == 1, "stale entries should have been pruned"
    assert window[0]["forecast_id"] == 1


def test_hard_size_backstop_still_applies(service, monkeypatch):
    monkeypatch.setattr(service, "_drift_window_size", 10, raising=False)

    rows = [
        {"forecast_id": i, "forecast_datetime": datetime.now().isoformat(),
         "predicted_load_mw": 100.0 + i}
        for i in range(25)
    ]
    service.record_forecast_rows(region="Tokyo", rows=rows)

    window = service._drift_windows_by_region["tokyo"]
    assert len(window) == 10
    # Oldest dropped, newest kept.
    assert window[-1]["forecast_id"] == 24
