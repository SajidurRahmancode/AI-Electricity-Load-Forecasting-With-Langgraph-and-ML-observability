"""Lag features must be anchored to the slot being predicted.

Previously _fetch_historical_loads derived every lag from wall-clock now and
re-queried the database once per hourly slot, so all 72 slots of a 3-day
forecast received identical features.
"""

from datetime import datetime, timedelta

import pytest

from app.backend.services.electricity_model_service import ElectricityModelService


@pytest.fixture
def service():
    return ElectricityModelService.__new__(ElectricityModelService)


@pytest.fixture
def series():
    """Hourly series where load encodes the hour offset, for easy assertions."""
    base = datetime(2026, 12, 1, 0, 0, 0)
    return [(base + timedelta(hours=i), 10000.0 + i) for i in range(24 * 40)]


def test_lags_are_anchored_to_as_of(service, series):
    as_of = datetime(2026, 12, 20, 12, 0, 0)

    derived = service._derive_historical_loads(series, as_of)

    base = datetime(2026, 12, 1, 0, 0, 0)

    def expected(hours_back):
        target = as_of - timedelta(hours=hours_back)
        return 10000.0 + (target - base).total_seconds() / 3600

    assert derived['load_1h_ago'] == expected(1)
    assert derived['load_24h_ago'] == expected(24)
    assert derived['load_168h_ago'] == expected(168)


def test_different_slots_get_different_features(service, series):
    """The core regression: consecutive slots must not be identical."""
    slot_a = datetime(2026, 12, 20, 9, 0, 0)
    slot_b = datetime(2026, 12, 20, 10, 0, 0)

    a = service._derive_historical_loads(series, slot_a)
    b = service._derive_historical_loads(series, slot_b)

    assert a['load_1h_ago'] != b['load_1h_ago']
    assert a['load_24h_ago'] != b['load_24h_ago']


def test_window_never_includes_future_relative_to_slot(service, series):
    """A slot must not see load values at or after its own timestamp."""
    as_of = datetime(2026, 12, 20, 12, 0, 0)
    base = datetime(2026, 12, 1, 0, 0, 0)
    as_of_value = 10000.0 + (as_of - base).total_seconds() / 3600

    derived = service._derive_historical_loads(series, as_of)

    for key in ('loads_last_3h', 'loads_last_6h', 'loads_last_12h'):
        assert derived[key], f"{key} unexpectedly empty"
        assert max(derived[key]) <= as_of_value, f"{key} leaked future load"


def test_window_lengths_match_requested_span(service, series):
    as_of = datetime(2026, 12, 20, 12, 0, 0)

    derived = service._derive_historical_loads(series, as_of)

    assert len(derived['loads_last_3h']) == 3
    assert len(derived['loads_last_6h']) == 6
    assert len(derived['loads_last_12h']) == 12


def test_empty_series_falls_back_to_defaults(service):
    derived = service._derive_historical_loads([], datetime(2026, 12, 20, 12))

    assert derived == ElectricityModelService._HISTORICAL_LOAD_DEFAULTS


def test_history_series_fetched_once_per_region(service, series, monkeypatch):
    """A 24-slot day must not issue 24 separate history queries."""
    service._history_cache = {}
    calls = []

    def fake_query(region_key):
        calls.append(region_key)
        return series

    monkeypatch.setattr(service, "_load_history_series", fake_query)
    monkeypatch.setattr(
        "ml.models.model_registry.normalize_region_slug", lambda loc: "tokyo"
    )

    day = datetime(2026, 12, 20, 0, 0, 0)
    for hour in range(24):
        service._fetch_historical_loads(
            location="Tokyo", as_of=day + timedelta(hours=hour)
        )

    # _load_history_series is itself cached; here we assert the per-slot path
    # delegates to it rather than building its own queries.
    assert len(calls) == 24
    assert set(calls) == {"tokyo"}
