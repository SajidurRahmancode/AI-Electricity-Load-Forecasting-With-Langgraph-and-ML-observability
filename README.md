# AI Electricity Load Forecasting (LangGraph + ML Observability)

Production-focused Flask app for electricity load forecasting with a minimal LangGraph orchestration layer, staged forecast pipeline, and request-level tracing.

## Current Architecture Snapshot

- Backend framework: Flask (MVC-style folder structure)
- Forecast orchestration: LangGraph StateGraph (2 nodes)
- Pipeline execution: ForecastPipeline
- Model service: ElectricityModelService
- Observability: trace_id correlation + JSONL tracing hooks
- Frontend: Jinja2 + Bootstrap + Chart.js

## LangGraph Orchestration (Current)

The orchestrated forecast path is intentionally minimal:

```mermaid
flowchart TD
  A[prepare_inputs] --> B[run_pipeline]
  B --> C[END]
```

- Node 1: prepare_inputs
- Node 2: run_pipeline (delegates to ForecastPipeline.run())
- Public trace contract: orchestration_trace.trace_id
- Fail-hard behavior: orchestrated path raises when LangGraph is unavailable

## API Endpoints

Authentication and health:

- POST /api/auth/login-json
- GET /api/health

Electricity forecasting:

- POST /api/forecast/electricity
- POST /api/forecast/electricity-orchestrated
- GET /api/electricity/model-status

## Forecast Response Notes

Typical successful response includes:

- success
- predicted_avg_mw / predicted_peak_mw / predicted_low_mw
- hourly_series
- model_info
- orchestration_trace.trace_id

## ML and Feature Pipeline Highlights

- artifact_loader.py: thread-safe artifact load
- feature_engineering.py: lag/rolling feature generation with causal target windows
- lag_hydration.py: inference-time lag/rolling hydration with fallback behavior
- electricity_feature_rows.py: single-row inference frame builder
- diurnal_profile.py: optional diurnal profile cache/multiplier helpers

## Repository Layout (Condensed)

```text
backend/
  controllers/
  services/
  ml/
  infrastructure/
  models/
  helpers/
  views/
frontend/
data/
docs/
```

## Quick Start

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open:

- http://127.0.0.1:5000/auth/login
- http://127.0.0.1:5000/auth/forecasts

## Testing

Targeted orchestration and pipeline checks:

```bash
python -m pytest test_forecast_orchestration_graph.py test_forecast_orchestration_routes.py -q
python -m pytest test_electricity_lag_hydration.py test_feature_engineering_lag_rolling.py test_forecast_pipeline.py -q
```

Full regression suite:

```bash
python -m pytest -q
```

Latest verified status in this workspace:

- 101 passed
- 32 skipped

## Documentation Index

- LangGraph architecture: LangGraph_overview.md
- Startup and smoke checks: STARTUP_GUIDE.md
- curl API checks: CURL_TESTS.md
- ML module summary: ML_FOLDER_EXPLAINED.md
- Data inventory: data/README.md
- Frontend notes: frontend/README.md
- Docs index: docs/README.md

## Notes

Some files in docs/archive/, Overleaf tex/, and historical planning reports are intentionally retained for traceability and may describe previous phases.
Use this README and LangGraph_overview.md as source-of-truth for current runtime behavior.
