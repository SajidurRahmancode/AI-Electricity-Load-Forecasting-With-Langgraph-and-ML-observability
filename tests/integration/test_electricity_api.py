import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from app.api_runners.run_api import app
from app.backend.models.user import User
from app.backend.infrastructure.auth_guard import require_auth
from app.backend.models import get_db
import app.backend.core.middleware as mw
from unittest.mock import MagicMock

mw.IS_DB_READY = True

mock_user = User(id=1, username="test_user", email="test@test.com")

# Override dependency
app.dependency_overrides[require_auth] = lambda: mock_user
app.dependency_overrides[get_db] = lambda: MagicMock()

client = TestClient(app)

@patch("app.backend.controllers.electricity_controller.ElectricityModelService")
@patch("app.backend.infrastructure.jma_weather_features.resolve_jma_daily_forecasts")
def test_forecast_electricity_orchestrated(mock_jma, mock_model_service):
    # Setup mocks
    mock_jma.return_value = {
        "_weather_source": "jma_live",
        "day_features": [{"forecast_temp": 25.0}]
    }
    
    mock_instance = MagicMock()
    mock_instance.predict_for_weather_orchestrated.return_value = {
        "success": True,
        "predicted_load_mw": 32000.0,
        "hourly_series": [],
        "orchestration_trace": {"trace_id": "test_trace"}
    }
    mock_model_service.return_value = mock_instance
    
    payload = {
        "location": "Tokyo",
        "days": 1
    }
    
    response = client.post("/api/forecast/electricity-orchestrated", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["predicted_load_mw"] == 32000.0
    mock_instance.predict_for_weather_orchestrated.assert_called_once()

@patch("app.backend.controllers.electricity_controller.ElectricityModelService")
def test_electricity_model_status(mock_model_service):
    mock_instance = MagicMock()
    mock_instance.get_model_info.return_value = {
        "available": True,
        "model_type": "LGBMRegressor",
        "version": "champion"
    }
    mock_model_service.return_value = mock_instance
    
    response = client.get("/api/electricity/model-status")
    
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["primary"]["available"] is True
    assert data["primary"]["model_type"] == "LGBMRegressor"

from app.backend.infrastructure.ml_observability import get_observability

@patch("app.backend.controllers.electricity_controller.get_observability")
def test_ml_observability_metrics(mock_get_obs_patch):
    mock_obs = MagicMock()
    mock_obs.get_dashboard_metrics.return_value = {
        "summary": {"total_predictions": 10},
        "latency": {"avg_ms": 45.0}
    }
    mock_get_obs_patch.return_value = mock_obs
    
    # We must also mock the actual observability dependency in the app if it's injected
    app.dependency_overrides[get_observability] = lambda: mock_obs
    
    response = client.get("/api/observability/metrics")
    
    assert response.status_code == 200
    data = response.json()
    assert data["summary"]["total_predictions"] == 10
