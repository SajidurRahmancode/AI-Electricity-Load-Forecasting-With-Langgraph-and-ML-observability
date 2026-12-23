"""Actuals must match predictions recorded by a different process.

Predictions are recorded by the API process; actual-load ingestion runs in the
worker. The drift windows are per-process, so matching has to fall back to the
persisted row or every post-boot forecast becomes a duplicate.
"""

from datetime import datetime

import pytest

from app.backend.infrastructure.ml_observability import MLObservabilityService


@pytest.fixture(autouse=True)
def _no_db_writes(monkeypatch):
    monkeypatch.setenv("OBSERVABILITY_DB_PERSIST", "false")


@pytest.fixture
def service(tmp_path):
    return MLObservabilityService(log_file=str(tmp_path / "obs.jsonl"))


def test_db_match_is_attempted_when_window_is_cold(service, monkeypatch):
    """A worker with an empty window must consult the persisted row."""
    calls = {}

    def fake_db_match(**kwargs):
        calls.update(kwargs)
        return {
            "predicted_load_mw": 28000.0,
            "error_pct": 0.0345,
            "match_method": "forecast_id_db",
            "forecast_id": kwargs.get("forecast_id"),
            "forecast_datetime": "2026-12-22T05:00:00",
            "horizon_hours": 72,
        }

    monkeypatch.setattr(
        "ml.monitoring.drift_detection.match_prediction_record_in_db", fake_db_match
    )

    result = service.record_actual_load_observation(
        region="Tokyo", actual_load_mw=29000.0, forecast_id=777
    )

    assert calls.get("forecast_id") == 777
    assert result["success"] is True
    assert result["match_method"] == "forecast_id_db"
    assert result["matched_existing_prediction"] is True
    assert result["predicted_load_mw"] == 28000.0


def test_db_match_mirrors_the_pair_into_the_local_window(service, monkeypatch):
    monkeypatch.setattr(
        "ml.monitoring.drift_detection.match_prediction_record_in_db",
        lambda **kw: {
            "predicted_load_mw": 28000.0,
            "error_pct": 0.0345,
            "match_method": "forecast_id_db",
            "forecast_id": 777,
            "forecast_datetime": "2026-12-22T05:00:00",
            "horizon_hours": 72,
        },
    )

    service.record_actual_load_observation(
        region="Tokyo", actual_load_mw=29000.0, forecast_id=777
    )

    window = service._drift_windows_by_region["tokyo"]
    assert len(window) == 1
    assert window[0]["actual_load_mw"] == 29000.0
    assert window[0]["error_pct"] is not None


def test_in_memory_match_short_circuits_the_db(service, monkeypatch):
    """A same-process match must not hit the database at all."""
    def _explode(**kwargs):
        raise AssertionError("DB match should not be attempted")

    service.record_forecast_rows(
        region="Tokyo",
        rows=[{
            "forecast_id": 42,
            "forecast_datetime": datetime(2026, 12, 22, 5).isoformat(),
            "horizon_hours": 72,
            "predicted_load_mw": 28000.0,
        }],
    )

    monkeypatch.setattr(
        "ml.monitoring.drift_detection.match_prediction_record_in_db", _explode
    )

    result = service.record_actual_load_observation(
        region="Tokyo", actual_load_mw=29000.0, forecast_id=42
    )

    assert result["match_method"] == "forecast_id"
    assert len(service._drift_windows_by_region["tokyo"]) == 1
