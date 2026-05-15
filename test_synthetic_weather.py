"""Tests for the synthetic weather generator.

Replaces test_jma_weather_features.py and test_jma_scraper_service_config.py.
No DB, no app context, no network required — pure unit tests.
"""

import pytest
from backend.scripts.synthetic_weather import generate_day_features, generate_daily_series


# ---------------------------------------------------------------------------
# generate_day_features
# ---------------------------------------------------------------------------

class TestGenerateDayFeatures:
    def test_all_months_produce_valid_temp(self):
        for month in range(1, 13):
            f = generate_day_features(month, 0)
            assert -20 <= f["forecast_temp"] <= 50, f"Bad temp for month {month}"

    def test_all_months_produce_valid_humidity(self):
        for month in range(1, 13):
            f = generate_day_features(month, 0)
            assert 30 <= f["forecast_humidity"] <= 95, f"Bad humidity for month {month}"

    def test_solar_non_negative(self):
        for month in range(1, 13):
            f = generate_day_features(month, 0)
            assert f["forecast_solar"] >= 0.5

    def test_rain_non_negative(self):
        for month in range(1, 13):
            for day in range(14):
                f = generate_day_features(month, day)
                assert f["forecast_rain"] >= 0.0

    def test_cloud_within_range(self):
        for month in range(1, 13):
            for day in range(14):
                f = generate_day_features(month, day)
                assert 0.0 <= f["forecast_cloud"] <= 10.0

    def test_temp_min_less_than_max(self):
        for month in range(1, 13):
            f = generate_day_features(month, 0)
            assert f["_temp_min"] < f["_temp_max"]

    def test_all_required_keys_present(self):
        required = {
            "forecast_temp", "forecast_humidity", "forecast_solar",
            "forecast_wind", "forecast_rain", "forecast_cloud",
            "_temp_min", "_temp_max",
        }
        f = generate_day_features(7, 0)
        assert required.issubset(f.keys())

    def test_summer_hotter_than_winter(self):
        summer = generate_day_features(8, 0)   # August
        winter = generate_day_features(1, 0)   # January
        assert summer["forecast_temp"] > winter["forecast_temp"]

    def test_rainy_season_more_rain(self):
        june = generate_day_features(6, 0)     # Rainy season
        january = generate_day_features(1, 0)  # Dry winter
        assert june["forecast_rain"] > january["forecast_rain"]

    def test_day_variation_differs_within_month(self):
        """Adjacent days should not be identical (sinusoidal variation)."""
        d0 = generate_day_features(7, 0)
        d3 = generate_day_features(7, 3)
        assert d0["forecast_temp"] != d3["forecast_temp"]

    def test_deterministic_same_call_same_result(self):
        """Same inputs always produce same output (no randomness)."""
        f1 = generate_day_features(5, 4)
        f2 = generate_day_features(5, 4)
        assert f1 == f2


# ---------------------------------------------------------------------------
# generate_daily_series
# ---------------------------------------------------------------------------

class TestGenerateDailySeries:
    def test_length_matches_days(self):
        for days in [1, 3, 7, 14]:
            series = generate_daily_series(days=days, month=7)
            assert len(series) == days

    def test_each_item_has_required_keys(self):
        required = {"forecast_temp", "forecast_humidity", "forecast_solar",
                    "forecast_wind", "forecast_rain", "forecast_cloud"}
        series = generate_daily_series(days=3, month=4)
        for item in series:
            assert required.issubset(item.keys())

    def test_defaults_to_current_month(self):
        """Calling without month= should not raise."""
        series = generate_daily_series(days=1)
        assert len(series) == 1

    def test_month_clamped_safely(self):
        """Out-of-range months are clamped, not raised."""
        s_low  = generate_daily_series(days=1, month=0)
        s_high = generate_daily_series(days=1, month=13)
        assert len(s_low) == 1
        assert len(s_high) == 1
