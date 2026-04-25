"""Pytest-safe WebSocket and LangGraph integration checks."""

import pytest


def test_websocket_and_langgraph_imports():
    from backend.services.websocket_service import LangGraphWebSocketService
    from backend.services.langgraph_service import get_langgraph_service

    assert LangGraphWebSocketService is not None
    assert get_langgraph_service is not None


def test_websocket_workflow_lifecycle():
    from backend.services.websocket_service import LangGraphWebSocketService

    ws_service = LangGraphWebSocketService()
    assert isinstance(ws_service.agent_definitions, dict)
    assert len(ws_service.agent_definitions) > 0

    workflow_id = ws_service.start_workflow(
        workflow_type="weather_prediction",
        params={"location": "Tokyo", "prediction_days": 3},
    )
    assert isinstance(workflow_id, str)
    assert workflow_id

    ws_service.update_agent_status(
        agent_id=f"{workflow_id}_data_collection",
        status="running",
        progress=0.5,
        message="integration test update",
        data={"test": True},
    )

    ws_service.stop_workflow(workflow_id)


def test_weather_service_import_optional_dependency():
    """Skip this check when optional Gemini transport deps are unavailable."""
    try:
        from backend.services.load_forecast_service import LoadForecastService
    except ModuleNotFoundError as exc:
        if "google.ai.generativelanguage_v1beta" in str(exc):
            pytest.skip("Optional Google generative language transport dependency is unavailable")
        raise

    assert LoadForecastService is not None