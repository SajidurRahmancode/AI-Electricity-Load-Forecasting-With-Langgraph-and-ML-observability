# AI Electricity Load Forecasting (LangGraph + ML Observability)

Production-focused FastAPI web application for electricity load forecasting featuring a minimal LangGraph orchestration layer, a staged feature engineering pipeline, real-time MLOps observability (MLflow), and request-level tracing.

## Current Architecture Snapshot

- **Backend Framework**: FastAPI (Strict MVC-style modular structure)
- **Forecast Orchestration**: LangGraph StateGraph (Minimal 1-node workflow)
- **Pipeline Execution**: `ForecastPipeline`
- **Model Service Layer**: `ElectricityModelService` (Integrating with MLflow Model Registry)
- **MLOps Observability**: `MLObservabilityService` with `trace_id` correlation, JSONL audit logs, rolling window percentiles, and dynamic feature importance extraction.
- **Background Jobs**: APScheduler running asynchronous scraping for real-time JMA weather data.
- **Frontend Stack**: Jinja2 + Bootstrap 5 + Chart.js

---

## LangGraph Orchestration (Current)

The orchestrated forecast path is intentionally minimal and stable:

```mermaid
flowchart TD
  A[run_pipeline] --> B[END]
```

- **Node 1**: `run_pipeline` (delegates to `ForecastPipeline.run()`)
- **Public Trace Contract**: `orchestration_trace.trace_id`
- **Fail-Hard Behavior**: Orchestrated path raises explicit errors when LangGraph dependencies are unconfigured

---

## API Endpoints

### Authentication & Health
- `POST /api/auth/login-json`
- `GET  /health`

### Electricity Forecasting & MLOps
- `POST /api/forecast/electricity`
- `POST /api/forecast/electricity-orchestrated`
- `GET  /api/electricity/model-status`
- `GET  /api/observability/metrics` *(Live MLOps telemetry, feature importances, rolling latencies, and routing stats)*

---

## Forecast Response Notes

A typical successful forecast API response includes:
- `success` (bool)
- `predicted_avg_mw` / `predicted_peak_mw` / `predicted_low_mw`
- `hourly_series` (Array of hourly timestamps and load values)
- `model_info` (Metadata regarding the active MLflow artifact)
- `orchestration_trace.trace_id` (Unique tracking identifier)

---

## ML and Feature Pipeline Highlights

- `artifact_loader.py`: Thread-safe, MLflow integration for model registry and dynamic extraction of feature importances from scikit-learn pipelines.
- `feature_engineering.py`: Lag and rolling mean feature generation with causal target windows.
- `lag_hydration.py`: Inference-time lag/rolling hydration for causal feature continuity.
- `training_utils.py`: Leakage-preventing data prep using proper train/test splits.
- `ml_observability.py`: In-memory ring buffer calculating rolling p50/p95/p99 latency percentiles.

---

## Repository Layout (Monorepo)

```text
ml/               # Machine Learning Domain
  databricks/     # Notebooks for end-to-end pipelines
  training/       # Training scripts and evaluation
  feature_engineering/
  models/
  data/
  monitoring/
app/              # Application Domain
  backend/        # FastAPI application (controllers, services, infrastructure)
  frontend/       # Jinja2 + Bootstrap 5 HTML views
  api_runners/    # Application entry points
  workers/        # APScheduler background workers
shared/           # Shared configurations, DB migrations, and data files
tests/            # Test suite (unit, integration, e2e)
docs/             # Project documentation
```

---

## 🕸️ Codebase Architecture (Graphify Insights)

Based on the latest Graphify Knowledge Graph extraction, the architecture has several highly connected "God Nodes" acting as critical hubs:
- **`MLObservabilityService`**: Bridges inference tracking, drift detection, and front-end metrics.
- **`JMAScraperLog` & `ElectricityModelService`**: Serve as data anchors for weather features and model metadata.
- **`DriftMonitor` & `RetrainPolicy`**: Core hubs inside the ML monitoring community.

These insights ensure our monorepo boundaries remain clean while identifying which services handle the most cross-domain traffic.

---

## Core Operational Scripts

### 1. Activate venv 
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Ingest Raw TEPCO Data & Build Training CSV
Scans raw data directories, decodes files, converts units to MW, hydrates JMA climate normals, deduplicates timestamps, and exports the final `shared/data/tepco_real_multiyear.csv`:
```powershell
python app/backend/scripts/build_tepco_dataset.py
```

### 3. Train LightGBM Model
Trains the core regressor pipeline using the multi-year real dataset, tracks experiments via MLflow, evaluates held-out test metrics ($R^2$, MAPE, MAE), and registers the model:
```powershell
python ml/training/train_electricity_model.py --csv shared/data/tepco_real_multiyear.csv
```
*(To overwrite or ignore quality gates, check the script's `argparse` options).*

### 4. Run Application
Starts the FastAPI application and the background APScheduler:
```powershell
python app/api_runners/app.py
```

---

## Quick Start

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app/api_runners/app.py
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

---

## Documentation Index
- **Data Inventory**: `data/README.md`
- **Frontend Notes**: `frontend/README.md`

## External Data Sources
- **TEPCO Data**: [TEPCO Past Load Data](https://www4.tepco.co.jp/en/forecast/html/download_year-e.html)
- **JMA Weather**: [Japan Meteorological Agency Past Data](https://www.data.jma.go.jp/risk/obsdl/index.php)
