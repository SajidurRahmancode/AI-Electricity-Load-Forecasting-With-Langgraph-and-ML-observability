"""Validation and per-slot resilience in the forecast path."""

import pytest
from pydantic import ValidationError

from app.backend.models.schemas import ForecastRequest


class TestIsHolidayValidation:
    """Bad is_holiday must be a 422 from the schema, not a 500 from the service."""

    def test_valid_values(self):
        assert ForecastRequest(is_holiday=1).is_holiday == 1
        assert ForecastRequest(is_holiday=0).is_holiday == 0

    def test_omitted_is_none(self):
        assert ForecastRequest().is_holiday is None

    def test_explicit_null_is_accepted(self):
        assert ForecastRequest(is_holiday=None).is_holiday is None

    @pytest.mark.parametrize("bad", ["x", "abc", 7, -2, [1]])
    def test_invalid_values_rejected(self, bad):
        with pytest.raises(ValidationError):
            ForecastRequest(is_holiday=bad)


class TestExtraKwargsAssembly:
    def test_none_is_holiday_does_not_raise(self):
        from app.backend.services.electricity_model_service import (
            ElectricityModelService,
            WeatherFeaturesPayload,
        )

        service = ElectricityModelService.__new__(ElectricityModelService)
        weather = WeatherFeaturesPayload(
            forecast_temp=20.0,
            forecast_humidity=60.0,
            forecast_solar=0.0,
            forecast_wind=3.0,
            forecast_rain=0.0,
            forecast_cloud=5.0,
            weather_code=1,
            precipitation_prob=10,
        )

        # Previously int(None) raised TypeError out of the service as a 500.
        result = service._assemble_extra_kwargs(
            request_data={"is_holiday": None},
            daily_weather=[],
            weather_features=weather,
            extra={},
        )

        # -1 is the "auto-detect from the calendar" sentinel; 0/1 are explicit.
        assert result["is_holiday"] in (-1, 0, 1)

    def test_explicit_is_holiday_is_preserved(self):
        from app.backend.services.electricity_model_service import (
            ElectricityModelService,
            WeatherFeaturesPayload,
        )

        service = ElectricityModelService.__new__(ElectricityModelService)
        weather = WeatherFeaturesPayload(
            forecast_temp=20.0,
            forecast_humidity=60.0,
            forecast_solar=0.0,
            forecast_wind=3.0,
            forecast_rain=0.0,
            forecast_cloud=5.0,
            weather_code=1,
            precipitation_prob=10,
        )

        result = service._assemble_extra_kwargs(
            request_data={"is_holiday": 1},
            daily_weather=[],
            weather_features=weather,
            extra={},
        )

        assert result["is_holiday"] == 1


class TestAggregateGuard:
    def test_empty_results_raise_instead_of_nan(self):
        from app.backend.services.forecast_pipeline import ForecastPipeline

        pipeline = ForecastPipeline.__new__(ForecastPipeline)

        from app.backend.services.forecast_pipeline import PipelineState

        pipeline._state = PipelineState()
        pipeline._state.skipped_slots = 24

        with pytest.raises(RuntimeError, match="No hourly slots"):
            pipeline._aggregate()

    def test_partial_results_still_aggregate(self):
        from app.backend.services.forecast_pipeline import (
            ForecastPipeline,
            PipelineState,
        )

        pipeline = ForecastPipeline.__new__(ForecastPipeline)
        pipeline._state = PipelineState()
        # Within the tolerated skip ratio: 3 skipped out of 24.
        pipeline._state.results = [28000.0, 29000.0, 30000.0] + [29000.0] * 18
        pipeline._state.skipped_slots = 3

        pipeline._aggregate()

        assert pipeline._state.peak == 30000.0
        assert pipeline._state.low == 28000.0


class TestSkipThreshold:
    def _pipeline(self, predicted, skipped):
        from app.backend.services.forecast_pipeline import (
            ForecastPipeline,
            PipelineState,
        )

        pipeline = ForecastPipeline.__new__(ForecastPipeline)
        pipeline._state = PipelineState()
        pipeline._state.results = [28000.0] * predicted
        pipeline._state.skipped_slots = skipped
        return pipeline

    def test_mostly_failed_forecast_is_not_reported_as_success(self):
        # 1 of 24 slots surviving is not a forecast.
        pipeline = self._pipeline(predicted=1, skipped=23)

        with pytest.raises(RuntimeError, match="Too many hourly slots failed"):
            pipeline._aggregate()

    def test_small_number_of_skips_is_tolerated(self):
        pipeline = self._pipeline(predicted=23, skipped=1)

        pipeline._aggregate()

        assert pipeline._state.avg == 28000.0


class TestIsHolidayAutoDetectSentinel:
    def test_minus_one_is_accepted(self):
        # -1 means "auto-detect from the holiday calendar"; rejecting it would
        # break the documented contract.
        assert ForecastRequest(is_holiday=-1).is_holiday == -1
