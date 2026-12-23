"""Feature drift must be reachable.

compute_region_drift averages per-feature mean-shift scores unweighted, so the
reported feature set deliberately excludes cyclical/calendar columns whose mean
is structurally constant and would dilute the score toward zero.
"""

import pytest

from app.backend.services.electricity_model_service import DRIFT_FEATURE_COLUMNS
from ml.monitoring.drift_detection import build_reference_profile, compute_region_drift

THRESHOLDS = {"feature": 0.35, "prediction": 0.30, "error": 0.40}


def _entry(temp, humidity=60.0, lag24=28000.0, predicted=28000.0, error_pct=0.02):
    return {
        "predicted_load_mw": predicted,
        "error_pct": error_pct,
        "features": {
            "Forecast_Temperature(°C)": temp,
            "Forecast_Humidity(%)": humidity,
            "lag_24h_load": lag24,
        },
    }


class TestCuratedFeatureSet:
    def test_excludes_structurally_constant_columns(self):
        """Cyclical/calendar features would dilute the averaged score."""
        for banned in (
            "hour", "hour_sin", "hour_cos",
            "month_sin", "month_cos",
            "Is_Weekend", "Is_Holiday", "day_of_week_num",
        ):
            assert banned not in DRIFT_FEATURE_COLUMNS

    def test_includes_the_features_that_actually_move(self):
        for expected in (
            "Forecast_Temperature(°C)",
            "Forecast_Humidity(%)",
            "lag_24h_load",
            "lag_168h_load",
        ):
            assert expected in DRIFT_FEATURE_COLUMNS


class TestFeatureDriftIsReachable:
    def test_no_features_yields_zero_drift(self):
        """The pre-fix behaviour: empty features make the threshold unreachable."""
        reference = build_reference_profile(
            [{"predicted_load_mw": 28000.0, "error_pct": 0.02, "features": {}}] * 10
        )
        recent = [{"predicted_load_mw": 28000.0, "error_pct": 0.02, "features": {}}] * 10

        result = compute_region_drift("tokyo", reference, recent, 5, THRESHOLDS)

        assert result["feature_drift_score"] == 0.0
        assert "feature_drift" not in result["breaches"]

    def test_stable_features_do_not_breach(self):
        reference = build_reference_profile([_entry(12.0 + (i % 3)) for i in range(30)])
        recent = [_entry(12.0 + (i % 3)) for i in range(30)]

        result = compute_region_drift("tokyo", reference, recent, 5, THRESHOLDS)

        assert result["per_feature_scores"], "feature scores should be populated"
        assert "feature_drift" not in result["breaches"]

    def test_temperature_shift_breaches_the_threshold(self):
        """A sustained +15C shift must now be detectable."""
        reference = build_reference_profile([_entry(12.0 + (i % 3)) for i in range(30)])
        recent = [_entry(27.0 + (i % 3)) for i in range(30)]

        result = compute_region_drift("tokyo", reference, recent, 5, THRESHOLDS)

        assert result["feature_drift_score"] > THRESHOLDS["feature"]
        assert "feature_drift" in result["breaches"]
        assert result["per_feature_scores"]["Forecast_Temperature(°C)"] > 0
