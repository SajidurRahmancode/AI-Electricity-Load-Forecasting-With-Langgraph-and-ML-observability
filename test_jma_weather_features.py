"""Tests for the JMA weather → electricity model feature bridge."""

from datetime import datetime, timedelta

import pytest

from backend.infrastructure.jma_weather_features import (
    _match_prefecture,
    _weather_code_to_features,
    _estimate_humidity_from_weather,
    _jma_day_to_features,
    _find_day_record,
)


# ---------------------------------------------------------------------------
# Prefecture matching
# ---------------------------------------------------------------------------

class TestMatchPrefecture:
    def test_exact_match(self):
        assert _match_prefecture("Tokyo") == "Tokyo"
        assert _match_prefecture("Osaka") == "Osaka"
        assert _match_prefecture("Hokkaido") == "Hokkaido"

    def test_case_insensitive(self):
        assert _match_prefecture("tokyo") == "Tokyo"
        assert _match_prefecture("OSAKA") == "Osaka"
        assert _match_prefecture("hokkaido") == "Hokkaido"

    def test_substring_match(self):
        assert _match_prefecture("Tokyo, Japan") == "Tokyo"
        assert _match_prefecture("near Osaka") == "Osaka"

    def test_no_match(self):
        assert _match_prefecture("New York") is None
        assert _match_prefecture("") is None
        assert _match_prefecture(None) is None

    def test_strict_mode_allows_tokyo_only(self, monkeypatch):
        monkeypatch.setenv("JMA_STRICT_LOCATION_MATCH", "1")
        assert _match_prefecture("Tokyo") == "Tokyo"
        assert _match_prefecture("Tokyo, Japan") == "Tokyo"
        assert _match_prefecture("near Osaka") is None


# ---------------------------------------------------------------------------
# Weather code → features
# ---------------------------------------------------------------------------

class TestWeatherCodeToFeatures:
    def test_sunny_code(self):
        features = _weather_code_to_features(100)
        assert features["forecast_cloud"] <= 3.0
        assert features["forecast_solar"] >= 5.0
        assert features["forecast_rain"] <= 1.0

    def test_cloudy_code(self):
        features = _weather_code_to_features(200)
        assert features["forecast_cloud"] >= 5.0
        assert features["forecast_solar"] <= 4.0

    def test_rainy_code(self):
        features = _weather_code_to_features(300)
        assert features["forecast_cloud"] >= 8.0
        assert features["forecast_solar"] <= 2.0
        assert features["forecast_rain"] >= 5.0

    def test_thunderstorm_code(self):
        features = _weather_code_to_features(302)
        assert features["forecast_rain"] >= 10.0
        assert features["forecast_cloud"] >= 9.0

    def test_none_code(self):
        assert _weather_code_to_features(None) == {}


# ---------------------------------------------------------------------------
# Humidity estimation
# ---------------------------------------------------------------------------

class TestEstimateHumidity:
    def test_rainy_high_humidity(self):
        h = _estimate_humidity_from_weather(300, 20.0)
        assert h >= 75.0

    def test_sunny_lower_humidity(self):
        h = _estimate_humidity_from_weather(100, 20.0)
        assert h <= 65.0

    def test_hot_sunny_even_lower(self):
        h_cool = _estimate_humidity_from_weather(100, 20.0)
        h_hot = _estimate_humidity_from_weather(100, 35.0)
        assert h_hot < h_cool

    def test_no_code_gives_default(self):
        h = _estimate_humidity_from_weather(None, None)
        assert 60.0 <= h <= 70.0


# ---------------------------------------------------------------------------
# JMA day record → model features
# ---------------------------------------------------------------------------

class TestJmaDayToFeatures:
    def test_full_record(self):
        record = {
            "temp_min": 18.0,
            "temp_max": 28.0,
            "weather_code": 100,
            "precipitation_prob": 10,
        }
        features = _jma_day_to_features(record)

        assert features["forecast_temp"] == 23.0  # midpoint of 18 and 28
        assert features["_temp_min"] == 18.0
        assert features["_temp_max"] == 28.0
        assert features["forecast_cloud"] <= 3.0
        assert features["forecast_solar"] >= 5.0
        assert "forecast_humidity" in features

    def test_only_max_temp(self):
        record = {"temp_max": 30.0}
        features = _jma_day_to_features(record)
        assert features["forecast_temp"] == 30.0
        assert features["_temp_min"] == 25.0  # fallback spread

    def test_only_min_temp(self):
        record = {"temp_min": 15.0}
        features = _jma_day_to_features(record)
        assert features["forecast_temp"] == 18.0  # min + 3
        assert features["_temp_max"] == 21.0

    def test_precipitation_scales_rain(self):
        # 0% precip should scale rain down
        record_dry = {"weather_code": 200, "precipitation_prob": 0}
        features_dry = _jma_day_to_features(record_dry)

        # 100% precip should scale rain up
        record_wet = {"weather_code": 200, "precipitation_prob": 100}
        features_wet = _jma_day_to_features(record_wet)

        assert features_wet["forecast_rain"] > features_dry["forecast_rain"]

    def test_empty_record(self):
        features = _jma_day_to_features({})
        # Should still return humidity from defaults
        assert "forecast_humidity" in features


# ---------------------------------------------------------------------------
# Day record finder
# ---------------------------------------------------------------------------

class TestFindDayRecord:
    def test_exact_date_match(self):
        records = [
            {"date": "2026-04-10T00:00:00+09:00", "temp_max": 20},
            {"date": "2026-04-11T00:00:00+09:00", "temp_max": 25},
            {"date": "2026-04-12T00:00:00+09:00", "temp_max": 22},
        ]
        target = datetime(2026, 4, 11, 14, 0, 0)
        result = _find_day_record(records, target)
        assert result["temp_max"] == 25

    def test_no_match_falls_back_to_first(self):
        records = [
            {"date": "2026-04-10T00:00:00+09:00", "temp_max": 20},
        ]
        target = datetime(2026, 4, 15, 14, 0, 0)
        result = _find_day_record(records, target)
        assert result["temp_max"] == 20

    def test_empty_list(self):
        assert _find_day_record([], datetime.now()) is None


# ---------------------------------------------------------------------------
# Temperature interpolation (on the model service)
# ---------------------------------------------------------------------------

class TestHourlyTempInterpolation:
    def test_min_around_5am_max_around_2pm(self):
        from backend.ml.electricity_feature_rows import interpolate_hourly_temp

        temp_min = 15.0
        temp_max = 30.0

        t5 = interpolate_hourly_temp(5, temp_min, temp_max)
        t14 = interpolate_hourly_temp(14, temp_min, temp_max)

        # 5am should be close to min, 2pm close to max
        assert t5 < t14
        assert abs(t5 - temp_min) < 3.0
        assert abs(t14 - temp_max) < 3.0

    def test_stays_within_range(self):
        from backend.ml.electricity_feature_rows import interpolate_hourly_temp

        temp_min = 10.0
        temp_max = 35.0

        for hour in range(24):
            t = interpolate_hourly_temp(hour, temp_min, temp_max)
            assert temp_min - 0.1 <= t <= temp_max + 0.1
