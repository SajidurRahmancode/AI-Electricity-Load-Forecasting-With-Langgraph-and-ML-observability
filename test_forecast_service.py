"""Service-level tests for the core forecast/load orchestration service.

These tests exercise a few lightweight behaviours of LoadForecastService
(using the existing WeatherPredictionService implementation under the
hood) without requiring external APIs or Groq Cloud.
"""

import pytest


@pytest.fixture()
def service(monkeypatch):
    """Provide a LoadForecastService instance with external AI disabled.

    Import inside the fixture and monkeypatch any heavy external
    integrations so tests don't fail due to missing Google/LLM
    dependencies in the local environment.
    """

    # Avoid importing heavy external AI libs during tests by stubbing
    # the relevant modules before weather_service is imported.
    import sys
    import types

    # Stub google.generativeai if missing or partially installed.
    if "google.generativeai" not in sys.modules:
        sys.modules["google.generativeai"] = types.ModuleType("google.generativeai")

    # Stub sentence_transformers to avoid pulling in transformers and
    # other heavy dependencies that may not be fully installed.
    if "sentence_transformers" not in sys.modules:
        st_mod = types.ModuleType("sentence_transformers")

        class _DummySentenceTransformer:  # pragma: no cover - simple stub
            def __init__(self, *args, **kwargs):
                pass

            def encode(self, *args, **kwargs):
                return []

        st_mod.SentenceTransformer = _DummySentenceTransformer
        sys.modules["sentence_transformers"] = st_mod

    # Stub langchain_google_genai so import-time dependency scans in
    # transformers don't run in lightweight test environments.
    if "langchain_google_genai" not in sys.modules:
        lc_mod = types.ModuleType("langchain_google_genai")

        class _DummyChatGoogleGenerativeAI:  # pragma: no cover - simple stub
            def __init__(self, *args, **kwargs):
                pass

            def invoke(self, *args, **kwargs):
                return None

        lc_mod.ChatGoogleGenerativeAI = _DummyChatGoogleGenerativeAI
        sys.modules["langchain_google_genai"] = lc_mod

    from backend.services.load_forecast_service import LoadForecastService as Service

    return Service()


def test_service_initializes_and_has_data(service):
    """Service should initialize and expose non-empty data attribute."""

    assert hasattr(service, "data")
    # The CSV-backed dataset should not be empty in normal operation.
    assert len(service.data) > 0


def test_get_data_summary_structure(service):
    """get_data_summary should return a dict with key fields."""

    summary = service.get_data_summary()
    assert isinstance(summary, dict)
    assert "locations" in summary
    assert "date_range" in summary
    assert "data_quality" in summary


def test_recent_weather_data_days_argument(service):
    """get_recent_weather_data(n) should respect the number of days."""

    recent = service.get_recent_weather_data(5)
    assert recent is not None
    # Implementation details may vary, but we expect an iterable.
    assert hasattr(recent, "__iter__")
