import pytest
from unittest.mock import MagicMock, patch

from app.backend.services.forecast_orchestration_graph import ForecastOrchestrationGraph

class MockObservabilityTrace:
    trace_id = "test-trace-123"

def test_forecast_orchestration_graph_success():
    mock_service = MagicMock()
    mock_obs = MagicMock()
    mock_obs.start_trace.return_value = MockObservabilityTrace()
    
    graph = ForecastOrchestrationGraph(
        service=mock_service,
        observability_service=mock_obs
    )
    
    with patch("app.backend.services.forecast_orchestration_graph.ForecastPipeline") as mock_pipeline_cls:
        mock_pipeline_inst = MagicMock()
        mock_pipeline_inst.run.return_value = {
            "success": True,
            "predictions": [30000.0]
        }
        mock_pipeline_cls.return_value = mock_pipeline_inst
        
        result = graph.run(
            location="Tokyo",
            days=1,
            forecast_temp=25.0,
            forecast_humidity=60.0,
            season="Summer"
        )
        
        assert result["trace_id"] == "test-trace-123"
        assert result["pipeline_response"]["success"] is True
        assert result["pipeline_response"]["predictions"] == [30000.0]
        assert "orchestration_trace" in result["pipeline_response"]
        
        mock_obs.start_trace.assert_called_once()
        mock_obs.end_trace.assert_called_once()
        
        # Verify kwargs sent to ForecastPipeline
        mock_pipeline_cls.assert_called_once_with(
            service=mock_service,
            location="Tokyo",
            days=1,
            forecast_temp=25.0,
            forecast_humidity=60.0,
            season="Summer"
        )

def test_forecast_orchestration_graph_failure():
    mock_service = MagicMock()
    mock_obs = MagicMock()
    mock_obs.start_trace.return_value = MockObservabilityTrace()
    
    graph = ForecastOrchestrationGraph(
        service=mock_service,
        observability_service=mock_obs
    )
    
    with patch("app.backend.services.forecast_orchestration_graph.ForecastPipeline") as mock_pipeline_cls:
        mock_pipeline_inst = MagicMock()
        mock_pipeline_inst.run.return_value = {
            "success": False,
            "error": "Pipeline failed"
        }
        mock_pipeline_cls.return_value = mock_pipeline_inst
        
        with pytest.raises(RuntimeError, match="Pipeline failed"):
            graph.run(
                location="Tokyo",
                days=1,
                forecast_temp=25.0,
                forecast_humidity=60.0,
                season="Summer"
            )
            
        mock_obs.start_trace.assert_called_once()
        mock_obs.end_trace.assert_called_once()
