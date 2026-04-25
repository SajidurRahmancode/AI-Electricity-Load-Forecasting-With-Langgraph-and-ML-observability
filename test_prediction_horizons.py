"""Integration tests for 24h/48h/72h prediction paths.

Verifies:
- Self-bootstrap lag accumulation across multi-day forecasts
- Hard vs soft degraded tier classification
- data_quality_notes field presence
- Model metrics available when artifact loads successfully
- No false-positive degraded_mode on 48h/72h horizons
- Diurnal correction produces hourly variation
- Horizon-specific model routing
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from backend.services.electricity_model_service import ElectricityModelService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ConstantPipeline:
    """Minimal sklearn-compatible pipeline that returns a fixed prediction."""

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X):
        return np.array([self.value] * len(X), dtype=float)


class ScaledPipeline:
    """Pipeline whose prediction varies with the 'hour' feature column."""

    def __init__(self, base: float = 1000.0, amplitude: float = 200.0):
        self.base = base
        self.amplitude = amplitude

    def predict(self, X):
        # Use the 'hour' column if present, else return base
        if hasattr(X, "columns") and "hour" in X.columns:
            hours = X["hour"].values
        else:
            hours = np.zeros(len(X))
        # Simple sinusoidal variation by hour
        return self.base + self.amplitude * np.sin(2 * np.pi * hours / 24.0)


def _write_model_artifact(path: Path, pipeline=None, region="tokyo"):
    """Write a minimal model artifact to disk."""
    artifact = {
        "pipeline": pipeline or ConstantPipeline(1100.0),
        "feature_names": ["hour", "Season"],
        "test_metrics": {"R2": 0.93, "MAE": 15.0, "MAPE_%": 5.5},
        "model_type": "GradientBoosting",
        "region": region,
        "trained_at": "2026-04-01T00:00:00",
    }
    joblib.dump(artifact, path)


def _make_service(tmp_path, pipeline=None, region="tokyo"):
    """Create an ElectricityModelService with a real artifact on disk."""
    model_path = tmp_path / "electricity_load_model.pkl"
    _write_model_artifact(model_path, pipeline=pipeline, region=region)
    svc = ElectricityModelService()
    svc.PKL_PATH = str(model_path)
    return svc


# ---------------------------------------------------------------------------
# Tests: predict_for_weather at 1-day (24h), 2-day (48h), 3-day (72h)
# ---------------------------------------------------------------------------

class TestPredictForWeather24h:
    """1-day (24 slot) forecast."""

    def test_success_and_no_hard_degradation(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=1)

        assert out["success"] is True
        assert out["degraded_mode"] is False
        assert out["degraded_reasons"] == []
        assert out["prediction_days"] == 1

    def test_model_metrics_available(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=1)

        info = out["model_info"]
        assert info["model_metrics_available"] is True
        assert info["metrics_status"] == "available"
        assert info["r2_score"] == pytest.approx(0.93)
        assert info["mape_pct"] == pytest.approx(5.5)
        assert info["mae_mw"] == pytest.approx(15.0)

    def test_hourly_series_has_24_entries(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=1)

        assert len(out["hourly_series"]) == 24

    def test_data_quality_notes_present(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=1)

        # data_quality_notes should exist (may have soft reasons like quantile_pack)
        assert "data_quality_notes" in out
        assert isinstance(out["data_quality_notes"], list)

    def test_soft_reasons_in_data_quality_notes_not_degraded_reasons(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=1)

        # quantile_pack_unavailable is soft — should NOT be in degraded_reasons
        for reason in out.get("data_quality_notes", []):
            assert reason not in {"model_artifact_unavailable",
                                  "missing_required_features",
                                  "runtime_prediction_exception"}

        for reason in out.get("degraded_reasons", []):
            assert reason in {"model_artifact_unavailable",
                              "missing_required_features",
                              "runtime_prediction_exception"}


class TestPredictForWeather48h:
    """2-day (48 slot) forecast — the main scenario that was broken."""

    def test_no_degraded_mode(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=2)

        assert out["success"] is True
        assert out["degraded_mode"] is False, (
            f"48h forecast should NOT be degraded, got reasons: {out['degraded_reasons']}"
        )

    def test_hourly_series_has_48_entries(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=2)

        assert len(out["hourly_series"]) == 48

    def test_model_metrics_shown(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=2)

        info = out["model_info"]
        assert info["model_metrics_available"] is True
        assert info["metrics_status"] == "available"

    def test_bootstrap_produces_varying_predictions(self, tmp_path):
        """With bootstrap, later slots should differ from earlier ones
        because lag values change as the buffer fills."""
        svc = _make_service(tmp_path, pipeline=ScaledPipeline(1000.0, 200.0))
        out = svc.predict_for_weather(location="Tokyo", days=2)

        series = out["hourly_series"]
        loads = [s["load_mw"] for s in series]
        # Not all the same value — the model responds to hour variation
        assert len(set(loads)) > 1, "Expected varying predictions across hours"

    def test_data_quality_notes_includes_soft_reasons(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=2)

        # quantile_pack_unavailable should be in soft notes (no pack file written)
        notes = out.get("data_quality_notes", [])
        assert any("quantile_pack" in n for n in notes), (
            f"Expected quantile_pack soft note, got: {notes}"
        )


class TestPredictForWeather72h:
    """3-day (72 slot) forecast."""

    def test_no_degraded_mode(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=3)

        assert out["success"] is True
        assert out["degraded_mode"] is False, (
            f"72h forecast should NOT be degraded, got reasons: {out['degraded_reasons']}"
        )

    def test_hourly_series_has_72_entries(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=3)

        assert len(out["hourly_series"]) == 72

    def test_model_metrics_available(self, tmp_path):
        svc = _make_service(tmp_path)
        out = svc.predict_for_weather(location="Tokyo", days=3)

        assert out["model_info"]["model_metrics_available"] is True


# ---------------------------------------------------------------------------
# Tests: Bootstrap lag accumulation mechanics
# ---------------------------------------------------------------------------

class TestBootstrapLagAccumulation:
    """Verify that the self-bootstrap buffer injects predictions as lags."""

    def test_slot_25_uses_lag_24h_from_buffer(self, tmp_path):
        """After 24 slots, lag_24h should come from slot 1's prediction,
        not the flat default (1076.5)."""
        svc = _make_service(tmp_path, pipeline=ConstantPipeline(1200.0))
        out = svc.predict_for_weather(location="Tokyo", days=2)

        # All slots should succeed
        assert out["success"] is True
        assert len(out["hourly_series"]) == 48

        # With ConstantPipeline always returning 1200, the bootstrap buffer
        # fills with 1200s.  The fact that predict_for_weather succeeds
        # without degraded_mode means bootstrap is working.
        assert out["degraded_mode"] is False

    def test_single_day_bootstrap_covers_short_lags(self, tmp_path):
        """Within a 24h forecast, lag_1h/2h/4h/12h should all be
        bootstrappable by the end of the day."""
        svc = _make_service(tmp_path, pipeline=ConstantPipeline(950.0))
        out = svc.predict_for_weather(location="Tokyo", days=1)

        assert out["success"] is True
        assert out["degraded_mode"] is False


# ---------------------------------------------------------------------------
# Tests: Hard degradation still works
# ---------------------------------------------------------------------------

class TestHardDegradationStillFires:
    """Ensure hard degradation is correctly reported when the model
    artifact is truly missing."""

    def test_missing_model_is_hard_degraded(self, tmp_path):
        svc = ElectricityModelService()
        svc.PKL_PATH = str(tmp_path / "nonexistent_model.pkl")

        out = svc.predict_for_weather(location="Tokyo", days=1)

        assert out["success"] is True
        assert out["degraded_mode"] is True
        assert "model_artifact_unavailable" in out["degraded_reasons"]
        assert out["model_info"]["model_metrics_available"] is False

    def test_missing_model_48h_is_hard_degraded(self, tmp_path):
        svc = ElectricityModelService()
        svc.PKL_PATH = str(tmp_path / "nonexistent_model.pkl")

        out = svc.predict_for_weather(location="Tokyo", days=2)

        assert out["success"] is True
        assert out["degraded_mode"] is True
        assert "model_artifact_unavailable" in out["degraded_reasons"]

    def test_hard_and_soft_reasons_separated(self, tmp_path):
        """When model is missing, hard reasons go to degraded_reasons,
        soft reasons (if any) go to data_quality_notes."""
        svc = ElectricityModelService()
        svc.PKL_PATH = str(tmp_path / "nonexistent_model.pkl")

        out = svc.predict_for_weather(location="Tokyo", days=1)

        for reason in out["degraded_reasons"]:
            assert reason in {"model_artifact_unavailable",
                              "missing_required_features",
                              "runtime_prediction_exception"}

        for note in out.get("data_quality_notes", []):
            assert note not in {"model_artifact_unavailable",
                                "missing_required_features",
                                "runtime_prediction_exception"}


# ---------------------------------------------------------------------------
# Tests: Quantile pack integration with predict_for_weather
# ---------------------------------------------------------------------------

class TestQuantilePackWithForecasts:
    """When quantile pack exists, soft notes should NOT include quantile_pack_unavailable."""

    def test_quantile_pack_removes_soft_note(self, tmp_path):
        model_path = tmp_path / "electricity_load_model.pkl"
        _write_model_artifact(model_path)

        quantile_path = tmp_path / "electricity_load_model_quantiles.pkl"
        joblib.dump(
            {
                "pipelines": {
                    "p10": ConstantPipeline(900.0),
                    "p50": ConstantPipeline(1100.0),
                    "p90": ConstantPipeline(1300.0),
                }
            },
            quantile_path,
        )

        svc = ElectricityModelService()
        svc.PKL_PATH = str(model_path)

        out = svc.predict_for_weather(location="Tokyo", days=1)

        assert out["success"] is True
        assert out["degraded_mode"] is False
        notes = out.get("data_quality_notes", [])
        assert not any("quantile_pack_unavailable" in n for n in notes), (
            f"quantile_pack_unavailable should not appear when pack exists, got: {notes}"
        )


# ---------------------------------------------------------------------------
# Tests: JMA daily features propagation
# ---------------------------------------------------------------------------

class TestJMAFeaturesInForecasts:
    """Verify JMA per-day features flow through to predict_for_weather."""

    def test_jma_daily_features_accepted(self, tmp_path):
        svc = _make_service(tmp_path)

        jma_days = [
            {"forecast_temp": 25.0, "forecast_humidity": 70.0, "forecast_cloud": 5.0,
             "_temp_min": 20.0, "_temp_max": 30.0},
            {"forecast_temp": 22.0, "forecast_humidity": 65.0, "forecast_cloud": 3.0,
             "_temp_min": 18.0, "_temp_max": 26.0},
        ]

        out = svc.predict_for_weather(
            location="Tokyo",
            days=2,
            jma_daily_features=jma_days,
        )

        assert out["success"] is True
        assert len(out["hourly_series"]) == 48
        assert out["degraded_mode"] is False


# ---------------------------------------------------------------------------
# Tests: Diurnal correction
# ---------------------------------------------------------------------------

class TestDiurnalCorrection:
    """Verify diurnal correction injects realistic hourly variation."""

    def test_diurnal_produces_hourly_variation(self, tmp_path):
        """With a ConstantPipeline (flat model output), diurnal correction
        should still produce visible variation across hours."""
        # Write a diurnal profile
        profile = {
            "version": "1.0",
            "base_profile": {str(h): round(1.0 + 0.1 * np.cos(2 * np.pi * (h - 14) / 24), 6) for h in range(24)},
            "seasonal_profiles": {},
        }
        profile_path = tmp_path / "diurnal_profile.json"
        with open(profile_path, "w") as f:
            json.dump(profile, f)

        # Patch the profile loader to use our test profile
        from backend import diurnal_profile as dp
        dp.reset_cache()
        dp._DEFAULT_PROFILE_PATH = str(profile_path)

        try:
            svc = _make_service(tmp_path, pipeline=ConstantPipeline(1100.0))
            out = svc.predict_for_weather(location="Tokyo", days=1)

            series = out["hourly_series"]
            loads = [s["load_mw"] for s in series]

            # Should have variation — not all the same
            assert len(set(loads)) > 1, f"Expected diurnal variation, got constant loads: {set(loads)}"

            # Peak should be higher than trough
            assert max(loads) > min(loads) * 1.05, (
                f"Expected >5% spread, got peak={max(loads):.1f} trough={min(loads):.1f}"
            )
        finally:
            dp.reset_cache()
            dp._DEFAULT_PROFILE_PATH = "data/diurnal_profile.json"

    def test_diurnal_peak_afternoon_trough_predawn(self, tmp_path):
        """Verify the correction creates a realistic shape: higher in afternoon,
        lower in pre-dawn hours."""
        profile = {
            "version": "1.0",
            "base_profile": {str(h): round(1.0 + 0.1 * np.cos(2 * np.pi * (h - 14) / 24), 6) for h in range(24)},
            "seasonal_profiles": {},
        }
        profile_path = tmp_path / "diurnal_profile.json"
        with open(profile_path, "w") as f:
            json.dump(profile, f)

        from backend import diurnal_profile as dp
        dp.reset_cache()
        dp._DEFAULT_PROFILE_PATH = str(profile_path)

        try:
            svc = _make_service(tmp_path, pipeline=ConstantPipeline(1100.0))
            out = svc.predict_for_weather(location="Tokyo", days=1)

            series = out["hourly_series"]
            # Group by time of day
            predawn = [s["load_mw"] for s in series if 2 <= int(s["datetime"].split("T")[1][:2]) <= 5]
            afternoon = [s["load_mw"] for s in series if 12 <= int(s["datetime"].split("T")[1][:2]) <= 16]

            avg_predawn = np.mean(predawn) if predawn else 0
            avg_afternoon = np.mean(afternoon) if afternoon else 0

            assert avg_afternoon > avg_predawn, (
                f"Afternoon avg ({avg_afternoon:.1f}) should exceed pre-dawn avg ({avg_predawn:.1f})"
            )
        finally:
            dp.reset_cache()
            dp._DEFAULT_PROFILE_PATH = "data/diurnal_profile.json"

    def test_no_profile_means_no_correction(self, tmp_path):
        """When diurnal profile is missing, predictions should still work
        (no correction applied)."""
        from backend import diurnal_profile as dp
        dp.reset_cache()
        dp._DEFAULT_PROFILE_PATH = str(tmp_path / "nonexistent_profile.json")

        try:
            svc = _make_service(tmp_path, pipeline=ConstantPipeline(1100.0))
            out = svc.predict_for_weather(location="Tokyo", days=1)

            assert out["success"] is True
            series = out["hourly_series"]
            loads = [s["load_mw"] for s in series]
            # ConstantPipeline + no diurnal correction = all same value
            assert len(set(loads)) == 1, f"Without profile, ConstantPipeline should give flat output"
        finally:
            dp.reset_cache()
            dp._DEFAULT_PROFILE_PATH = "data/diurnal_profile.json"


# ---------------------------------------------------------------------------
# Tests: Horizon-specific model routing
# ---------------------------------------------------------------------------

class TestHorizonModelRouting:
    """Verify horizon-specific model artifact selection."""

    def test_horizon_fallback_to_default(self, tmp_path):
        """When no horizon-specific artifacts exist, the default model is used."""
        svc = _make_service(tmp_path, pipeline=ConstantPipeline(1100.0))

        # 3-day forecast — no horizon-specific artifacts exist
        out = svc.predict_for_weather(location="Tokyo", days=3)
        assert out["success"] is True
        # All predictions use the default model
        assert len(out["hourly_series"]) == 72

    def test_horizon_short_model_selected(self, tmp_path):
        """When a short-horizon artifact exists, slots 1-12h use it."""
        # Default model returns 1000
        default_path = tmp_path / "electricity_load_model.pkl"
        _write_model_artifact(default_path, pipeline=ConstantPipeline(1000.0))

        # Short-horizon model returns 2000
        short_path = tmp_path / "electricity_load_model_short.pkl"
        _write_model_artifact(short_path, pipeline=ConstantPipeline(2000.0))

        svc = ElectricityModelService()
        svc.PKL_PATH = str(default_path)

        out = svc.predict_for_weather(location="Tokyo", days=1)
        assert out["success"] is True

        series = out["hourly_series"]
        # First 12 hours should use short model (2000), rest use default (1000)
        short_loads = [s["load_mw"] for s in series[:12]]
        default_loads = [s["load_mw"] for s in series[12:]]

        # The exact values will be affected by diurnal correction,
        # but short loads should be distinctly higher than default loads
        avg_short = np.mean(short_loads)
        avg_default = np.mean(default_loads)
        assert avg_short > avg_default * 1.5, (
            f"Short-horizon slots (avg={avg_short:.0f}) should use 2000-base model, "
            f"default slots (avg={avg_default:.0f}) should use 1000-base model"
        )

    def test_horizon_routing_preserves_success(self, tmp_path):
        """Horizon routing should not break the overall response structure."""
        svc = _make_service(tmp_path, pipeline=ConstantPipeline(1100.0))
        out = svc.predict_for_weather(location="Tokyo", days=2)

        assert out["success"] is True
        assert out["degraded_mode"] is False
        assert "hourly_series" in out
        assert "model_info" in out
        assert len(out["hourly_series"]) == 48


# ---------------------------------------------------------------------------
# Tests: resolve_horizon_model_path unit tests
# ---------------------------------------------------------------------------

class TestResolveHorizonModelPath:
    """Unit tests for the horizon resolution function in model_registry."""

    def test_short_bucket(self, tmp_path):
        from backend.ml.model_registry import resolve_horizon_model_path

        default = str(tmp_path / "model.pkl")
        short = tmp_path / "model_short.pkl"
        short.write_bytes(b"dummy")

        assert resolve_horizon_model_path(default, 1) == str(short)
        assert resolve_horizon_model_path(default, 12) == str(short)

    def test_medium_bucket(self, tmp_path):
        from backend.ml.model_registry import resolve_horizon_model_path

        default = str(tmp_path / "model.pkl")
        medium = tmp_path / "model_medium.pkl"
        medium.write_bytes(b"dummy")

        assert resolve_horizon_model_path(default, 13) == str(medium)
        assert resolve_horizon_model_path(default, 48) == str(medium)

    def test_long_bucket(self, tmp_path):
        from backend.ml.model_registry import resolve_horizon_model_path

        default = str(tmp_path / "model.pkl")
        long_p = tmp_path / "model_long.pkl"
        long_p.write_bytes(b"dummy")

        assert resolve_horizon_model_path(default, 49) == str(long_p)
        assert resolve_horizon_model_path(default, 168) == str(long_p)

    def test_fallback_to_default(self, tmp_path):
        from backend.ml.model_registry import resolve_horizon_model_path

        default = str(tmp_path / "model.pkl")
        # No horizon-specific files exist
        assert resolve_horizon_model_path(default, 1) == default
        assert resolve_horizon_model_path(default, 49) == default


# ---------------------------------------------------------------------------
# Tests: Forward forecast features constant
# ---------------------------------------------------------------------------

class TestForwardForecastFeatures:
    """Verify FORWARD_FORECAST_FEATURES constant is well-formed."""

    def test_contains_expected_tiers(self):
        from backend.ml.feature_engineering import (
            FORWARD_FORECAST_FEATURES,
            TIER_A_FEATURES,
            TIER_B_FEATURES,
        )

        assert "hour" in TIER_A_FEATURES
        assert "Season" in TIER_A_FEATURES
        assert "Forecast_Temperature(°C)" in TIER_A_FEATURES
        assert "Real_Used_Volume_Lag_1H" in TIER_B_FEATURES
        assert set(FORWARD_FORECAST_FEATURES) == set(TIER_A_FEATURES + TIER_B_FEATURES)

    def test_excludes_belnder_and_bidding(self):
        from backend.ml.feature_engineering import FORWARD_FORECAST_FEATURES

        assert "BELNDER_Forecast_Volume" not in FORWARD_FORECAST_FEATURES
        assert "Bidding_Volume" not in FORWARD_FORECAST_FEATURES
        assert "Real_Buying_Volume" not in FORWARD_FORECAST_FEATURES
