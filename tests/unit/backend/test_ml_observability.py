import os
import json
import tempfile
import pytest
from unittest.mock import patch

from app.backend.infrastructure.ml_observability import MLObservabilityService

@pytest.fixture
def temp_log_file():
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    yield path
    os.remove(path)

@patch("app.backend.infrastructure.observability_drift.DriftMonitor")
@patch("app.backend.infrastructure.observability_retrain.RetrainPolicy")
def test_ml_observability_tracing(mock_retrain, mock_drift, temp_log_file):
    # Initialize service with a temporary log file
    service = MLObservabilityService(log_file=temp_log_file)
    
    # 1. Start a trace
    trace = service.start_trace(
        location="Tokyo",
        days=1,
        method="test_method"
    )
    
    assert trace.trace_id is not None
    assert trace.location == "Tokyo"
    assert trace.method == "test_method"
    assert len(service._active) == 1
    
    # 2. End the trace successfully
    result = {
        "confidence_level": "high",
        "model_used": "lightgbm_v3"
    }
    finished_trace = service.end_trace(trace, success=True, result=result)
    
    # Check trace updates
    assert finished_trace.duration_ms is not None
    assert finished_trace.confidence_score == 0.80  # "high" maps to 0.80
    assert finished_trace.model_used == "lightgbm_v3"
    
    # Check service state
    assert len(service._active) == 0
    assert len(service._window) == 1
    
    # Check JSONL log
    with open(temp_log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) == 1
        log_data = json.loads(lines[0])
        assert log_data["trace_id"] == trace.trace_id
        assert log_data["success"] is True

@patch("app.backend.infrastructure.observability_drift.DriftMonitor")
@patch("app.backend.infrastructure.observability_retrain.RetrainPolicy")
def test_ml_observability_dashboard_metrics(mock_retrain, mock_drift, temp_log_file):
    service = MLObservabilityService(log_file=temp_log_file)
    
    # Add a few traces
    for i in range(5):
        trace = service.start_trace(location="Tokyo", days=1, method="api")
        service.end_trace(
            trace, 
            success=(i < 4), # 4 successes, 1 failure (80% success rate)
            result={"confidence_score": 0.9 if i < 4 else 0.4}
        )
        
    metrics = service.get_dashboard_metrics()
    
    assert metrics["summary"]["total_predictions"] == 5
    assert metrics["summary"]["success_rate_pct"] == 80.0
    
    # Check quality
    # 4 high conf (0.9), 1 low conf (0.4) -> avg = (3.6 + 0.4)/5 = 0.8
    assert metrics["quality"]["avg_confidence"] == 0.8
    assert metrics["quality"]["high_conf_rate_pct"] == 80.0 # 4 out of 5 >= 0.8
