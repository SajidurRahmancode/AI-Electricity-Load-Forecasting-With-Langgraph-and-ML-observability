# AI Electricity Load Forecasting (LangGraph + ML Observability)

Production-focused Flask web application for electricity load forecasting featuring a minimal LangGraph orchestration layer, a staged feature engineering pipeline, real-time MLOps observability, and request-level tracing.

## Current Architecture Snapshot

- **Backend Framework**: Flask (Strict MVC-style modular structure)
- **Forecast Orchestration**: LangGraph StateGraph (Minimal 2-node workflow)
- **Pipeline Execution**: `ForecastPipeline`
- **Model Service Layer**: `ElectricityModelService`
- **MLOps Observability**: `MLObservabilityService` with `trace_id` correlation, JSONL audit logs, and rolling window percentiles
- **Frontend Stack**: Jinja2 + Bootstrap 5 + Chart.js

---

## LangGraph Orchestration (Current)

The orchestrated forecast path is intentionally minimal and stable:

```mermaid
flowchart TD
  A[prepare_inputs] --> B[run_pipeline]
  B --> C[END]
```

- **Node 1**: `prepare_inputs`
- **Node 2**: `run_pipeline` (delegates to `ForecastPipeline.run()`)
- **Public Trace Contract**: `orchestration_trace.trace_id`
- **Fail-Hard Behavior**: Orchestrated path raises explicit errors when LangGraph dependencies are unconfigured

---

## API Endpoints

### Authentication & Health
- `POST /api/auth/login-json`
- `GET  /api/health`

### Electricity Forecasting & MLOps
- `POST /api/forecast/electricity`
- `POST /api/forecast/electricity-orchestrated`
- `GET  /api/electricity/model-status`
- `GET  /api/observability/metrics` *(Live MLOps telemetry, rolling latencies, and routing stats)*

---

## Forecast Response Notes

A typical successful forecast API response includes:
- `success` (bool)
- `predicted_avg_mw` / `predicted_peak_mw` / `predicted_low_mw`
- `hourly_series` (Array of hourly timestamps and load values)
- `model_info` (Metadata regarding the active scikit-learn artifact)
- `orchestration_trace.trace_id` (Unique tracking identifier)

---

## ML and Feature Pipeline Highlights

- `artifact_loader.py`: Thread-safe, lazy-loading scikit-learn artifact caching
- `feature_engineering.py`: Lag and rolling mean feature generation with causal target windows
- `lag_hydration.py`: Inference-time lag/rolling hydration with synthetic fallback behavior
- `electricity_feature_rows.py`: Single-row inference dataframe builder
- `ml_observability.py`: In-memory `collections.deque(maxlen=1000)` ring buffer calculating rolling p50/p95/p99 latency percentiles

---

## Repository Layout (Condensed)

```text
backend/
  controllers/    # Thin HTTP route handlers & auth guards
  services/       # Business domain logic & orchestration
  ml/             # Artifact loading & feature engineering
  infrastructure/ # MLOps observability, logging, & DB config
  models/         # SQLAlchemy ORM entities
  helpers/        # Shared utility functions
  views/          # WTForms definitions
frontend/
  static/         # Vanilla JS, CSS, & Chart.js configurations
  templates/      # Jinja2 Bootstrap 5 HTML views
data/             # Real TEPCO CSVs & serialized .pkl artifacts
docs/             # Architectural documentation & guides
```

---

## Core Operational Scripts

### 1. Ingest Raw TEPCO Data & Build Training CSV
Scans `data/tepco_raw/`, decodes Shift-JIS files, converts units to MW, hydrates JMA climate normals, deduplicates timestamps, and exports `data/real_training_data.csv`:
```powershell
python -m backend.scripts.import_tepco_historical
```

### 2. Train GradientBoosting Model
Trains the core scikit-learn regressor pipeline using the specified dataset, evaluates held-out test metrics ($R^2$, MAPE, MAE), and serializes the `.pkl` artifact:
```powershell
python train_electricity_model.py --csv data/Generated_electricity_load_japan_past365days.csv
```

### 3. Run Standalone Test Runner
Executes the custom POC verification suite to validate structural integrity, database readiness, auth guards, artifact loading, and MLOps telemetry:
```powershell
python run_poc_tests.py
```

---

## Quick Start

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### Live Application Views
Once the server is running, access the application in your browser:
- **Login**: http://127.0.0.1:5000/auth/login
- **Dashboard**: http://127.0.0.1:5000/auth/dashboard
- **Electricity Forecasts**: http://127.0.0.1:5000/auth/forecasts
- **ML Observability & Model Health**: http://127.0.0.1:5000/auth/observability

---

## Testing

Execute the standalone custom test runner to verify structural integrity and core functionality:

```powershell
python run_poc_tests.py
```

**Latest verified status in this workspace:**
- `STATUS: SUCCESS (All POC checks operating as expected)`

---

## Documentation Index

- **LangGraph Architecture**: `LangGraph_overview.md`
- **Startup & Smoke Checks**: `STARTUP_GUIDE.md`
- **cURL API Checks**: `CURL_TESTS.md`
- **ML Module Summary**: `ML_FOLDER_EXPLAINED.md`
- **Data Inventory**: `data/README.md`
- **Frontend Notes**: `frontend/README.md`
- **Docs Index**: `docs/README.md`

---

## Notes

Some files in `docs/archive/`, `Overleaf tex/`, and historical planning reports are intentionally retained for traceability and may describe previous phases. Use this `README.md` and `LangGraph_overview.md` as the definitive source-of-truth for active runtime behavior.
