"""Inference-level tests for DB lag hydration and degraded behavior."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from sqlalchemy.sql import column

from backend.services.electricity_model_service import ElectricityModelService


class _CapturePipeline:
    def __init__(self):
        self.last_X = None

    def predict(self, X):
        self.last_X = X.copy()
        return np.array([1200.0])


class _ConstPipe:
    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X):
        return np.array([self.value])


def _artifact_with_pipeline(pipeline):
    return {
        "feature_names": [
            "BELNDER_Forecast_Volume",
            "Real_Used_Volume_Lag_1H",
            "Real_Used_Volume_Lag_24H",
            "Real_Used_Volume_RollingMean_4H",
            "Season",
        ],
        "pipeline": pipeline,
        "test_metrics": {"R2": 0.92, "MAPE_%": 6.0, "MAE": 18.0},
        "model_type": "RandomForest",
        "region": "tokyo",
        "version": "2.0",
        "trained_at": "2026-04-04T12:00:00",
    }


def _quantile_pack():
    return {
        "pipelines": {
            "p10": _ConstPipe(1100.0),
            "p50": _ConstPipe(1200.0),
            "p90": _ConstPipe(1300.0),
        }
    }


def test_db_history_hydrates_load_lags_without_lag_degradation(monkeypatch):
    service = ElectricityModelService(pkl_path="data/nonexistent.pkl")
    pipeline = _CapturePipeline()
    artifact = _artifact_with_pipeline(pipeline)

    dt = datetime(2025, 1, 10, 12, 0, 0)
    history = [
        (dt - timedelta(hours=h), float(1000 + h))
        for h in range(200, -1, -1)
    ]

    monkeypatch.setattr(service, "_load_artifact_for_path", lambda _path: artifact)
    monkeypatch.setattr(service, "_load_quantile_pack", lambda _path: _quantile_pack())
    monkeypatch.setattr(service, "_query_recent_actual_loads", lambda **_kwargs: history)

    result = service.predict(
        location="Tokyo",
        datetime_str=dt.isoformat(),
        day_of_week="Friday",
        season="Winter",
        forecast_temp=12.0,
        forecast_humidity=60.0,
    )

    assert result["success"] is True
    assert result["degraded_mode"] is False
    reasons = result.get("degraded_reasons") or []
    assert not any(reason.startswith("load_lag_history_unavailable") for reason in reasons)

    assert pipeline.last_X is not None
    assert float(pipeline.last_X["Real_Used_Volume_Lag_1H"].iloc[0]) == 1001.0
    assert float(pipeline.last_X["Real_Used_Volume_Lag_24H"].iloc[0]) == 1024.0


def test_missing_db_history_sets_lag_degraded_reasons(monkeypatch):
    service = ElectricityModelService(pkl_path="data/nonexistent.pkl")
    artifact = _artifact_with_pipeline(_CapturePipeline())

    monkeypatch.setattr(service, "_load_artifact_for_path", lambda _path: artifact)
    monkeypatch.setattr(service, "_load_quantile_pack", lambda _path: _quantile_pack())
    monkeypatch.setattr(service, "_query_recent_actual_loads", lambda **_kwargs: [])

    result = service.predict(
        location="Tokyo",
        datetime_str=datetime(2025, 1, 10, 12, 0, 0).isoformat(),
        day_of_week="Friday",
        season="Winter",
        forecast_temp=12.0,
        forecast_humidity=60.0,
    )

    assert result["success"] is True
    assert result["degraded_mode"] is True
    reasons = result.get("degraded_reasons") or []
    assert any(reason.startswith("load_lag_history_unavailable") for reason in reasons)
    assert result.get("fallback_policy") == "lag_history_default_fallback"


def test_query_recent_actual_loads_uses_legacy_region_fallback(monkeypatch):
    service = ElectricityModelService(pkl_path="data/nonexistent.pkl")
    dt = datetime(2025, 1, 10, 12, 0, 0)

    class _Row:
        def __init__(self, region, ts, actual):
            self.region = region
            self.forecast_datetime = ts
            self.actual_load_mw = actual

    class _Query:
        def __init__(self, fallback_rows):
            self._fallback_rows = list(fallback_rows)
            self._all_calls = 0

        def filter(self, *_args, **_kwargs):
            return self

        def order_by(self, *_args, **_kwargs):
            return self

        def all(self):
            self._all_calls += 1
            if self._all_calls == 1:
                return []
            return self._fallback_rows

    query = _Query(
        [
            _Row("tokyo, japan", dt - timedelta(hours=1), 1010.0),
            _Row("osaka", dt - timedelta(hours=1), 888.0),
        ]
    )

    class _DummyForecastActualLoadLink:
        region = column("region")
        forecast_datetime = column("forecast_datetime")

    _DummyForecastActualLoadLink.query = query

    monkeypatch.setattr("backend.models.ForecastActualLoadLink", _DummyForecastActualLoadLink, raising=False)

    series = service._query_recent_actual_loads(location="Tokyo Japan", as_of=dt)

    assert len(series) == 1
    assert series[0][1] == 1010.0


def test_sparse_history_backfills_lag_windows_without_unavailable_reasons(monkeypatch):
    service = ElectricityModelService(pkl_path="data/nonexistent.pkl")
    artifact = _artifact_with_pipeline(_CapturePipeline())

    dt = datetime(2025, 1, 10, 12, 0, 0)
    sparse_history = [
        (dt - timedelta(hours=h), float(1000 + h))
        for h in range(10, -1, -1)
    ]

    monkeypatch.setattr(service, "_load_artifact_for_path", lambda _path: artifact)
    monkeypatch.setattr(service, "_load_quantile_pack", lambda _path: _quantile_pack())
    monkeypatch.setattr(service, "_query_recent_actual_loads", lambda **_kwargs: sparse_history)

    result = service.predict(
        location="Tokyo",
        datetime_str=dt.isoformat(),
        day_of_week="Friday",
        season="Winter",
        forecast_temp=12.0,
        forecast_humidity=60.0,
    )

    assert result["success"] is True
    assert result["degraded_mode"] is False
    reasons = result.get("degraded_reasons") or []
    assert not any(reason.startswith("load_lag_history_unavailable") for reason in reasons)


def test_query_recent_actual_loads_uses_load_forecast_surrogate_when_no_actual_links(monkeypatch):
    service = ElectricityModelService(pkl_path="data/nonexistent.pkl")
    dt = datetime(2025, 1, 10, 12, 0, 0)

    class _Row:
        def __init__(self, region=None, location=None, ts=None, actual=None, predicted=None):
            self.region = region
            self.location = location
            self.forecast_datetime = ts
            self.actual_load_mw = actual
            self.predicted_load_mw = predicted

    class _Query:
        def __init__(self, rows):
            self._rows = list(rows)

        def filter(self, *_args, **_kwargs):
            return self

        def order_by(self, *_args, **_kwargs):
            return self

        def all(self):
            return self._rows

    class _DummyForecastActualLoadLink:
        region = column("region")
        forecast_datetime = column("forecast_datetime")
        query = _Query([])

    class _DummyLoadForecast:
        location = column("location")
        forecast_datetime = column("forecast_datetime")
        query = _Query(
            [
                _Row(location="tokyo, japan", ts=dt - timedelta(hours=1), predicted=1205.0),
                _Row(location="osaka", ts=dt - timedelta(hours=1), predicted=999.0),
            ]
        )

    monkeypatch.setattr("backend.models.ForecastActualLoadLink", _DummyForecastActualLoadLink, raising=False)
    monkeypatch.setattr("backend.models.LoadForecast", _DummyLoadForecast, raising=False)

    series = service._query_recent_actual_loads(location="Tokyo Japan", as_of=dt)

    assert len(series) == 1
    assert series[0][1] == 1205.0
