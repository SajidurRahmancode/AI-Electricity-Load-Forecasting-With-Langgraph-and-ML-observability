"""Tests for drift detection and retrain trigger policy."""

from backend.infrastructure.ml_observability import MLObservabilityService


def test_drift_policy_triggers_retrain_when_breaches_accumulate(tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))

    # Keep tests fast by shrinking windows and lowering thresholds.
    obs._drift_reference_min = 20
    obs._drift_window_size = 80
    obs._required_consecutive_breaches = 1
    obs._retrain_cooldown_seconds = 0
    obs._feature_drift_threshold = 0.3
    obs._prediction_drift_threshold = 0.3

    region = "tokyo"

    for _ in range(24):
        obs.record_load_prediction(
            region=region,
            predicted_load_mw=1000.0,
            features={"forecast_temp": 16.0, "forecast_humidity": 60.0},
        )

    for _ in range(24):
        obs.record_load_prediction(
            region=region,
            predicted_load_mw=1450.0,
            features={"forecast_temp": 33.0, "forecast_humidity": 82.0},
        )

    decision = obs.evaluate_retrain_need(region)

    assert decision["trigger_retrain"] is True
    assert region in decision["regions_triggered"]
    assert decision["region_reports"]
    assert decision["region_reports"][0]["breaches"]


def test_register_retrain_result_resets_breach_counter_on_success(tmp_path):
    obs = MLObservabilityService(log_file=str(tmp_path / "ml_obs.jsonl"))
    region = "osaka"

    obs._drift_state_by_region[region] = {
        "consecutive_breaches": 3,
        "last_triggered_at": None,
    }

    obs.register_retrain_result(region=region, success=True, details={"model": "gb"})

    status = obs.get_retrain_status()
    assert status["drift_state"][region]["consecutive_breaches"] == 0
    assert status["recent_retrain_events"][-1]["success"] is True
