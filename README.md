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

## 🏗️ System Architecture Diagrams

### 1. High-Level Domain Architecture
```mermaid
graph TD
    subgraph Frontend [Frontend Interface]
        UI[Jinja2 + Bootstrap 5 / Chart.js]
    end

    subgraph AppDomain [Application Domain app/]
        Controllers[FastAPI Controllers]
        Services[Services layer]
        DB[(electricity_load.db)]
        Jobs[APScheduler Background Jobs]
        
        Controllers --> Services
        Services --> DB
        Jobs --> DB
    end

    subgraph MLDomain [Machine Learning Domain ml/]
        Pipeline[Databricks Pipeline]
        Features[Feature Engineering]
        Registry[(MLflow Registry mlflow.db)]
        Monitor[Drift Monitor / Retrain Policy]
        
        Pipeline --> Features
        Features --> Registry
        Monitor --> Registry
    end
    
    UI -->|HTTP requests| Controllers
    Services -->|Loads model artifacts| Registry
    Services -->|Logs inference telemetry| Monitor
    Jobs -->|Triggers data ingestion| Features
```

### 2. Orchestrated Forecast Data Flow
```mermaid
flowchart LR
    Req[POST /api/forecast/electricity] --> Ctrl[Electricity Controller]
    Ctrl --> Orch[ForecastOrchestrationGraph]
    Orch --> Pipe[ForecastPipeline]
    
    subgraph Pipeline Services
        Pipe --> Scraper[JMAScraperService]
        Pipe --> Mdl[ElectricityModelService]
        Pipe --> Obs[MLObservabilityService]
    end
    
    Scraper -.->|Weather Features| Mdl
    Mdl -.->|Predicted Load| Pipe
    Pipe -.->|Telemetry| Obs
    
    Pipe --> Res[Forecast Response with trace_id]
```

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

## 🕸️ Knowledge Graph (Graphify)

We have generated an interactive Knowledge Graph of this entire codebase using `graphify`. This graph extracts structural connections (AST) to map out how all files, functions, and modules interact.

- **[Interactive Graph Visualization](file:///o:/portfolio/Github%20upload/AI%20Electricity%20Load%20Forecasting%20With%20Langgraph%20and%20ML%20observability/graphify-out/graph.html)**: Open this in any browser to visually explore the architecture, zoom into communities, and see cross-module dependencies.
- **[Knowledge Graph Report](file:///o:/portfolio/Github%20upload/AI%20Electricity%20Load%20Forecasting%20With%20Langgraph%20and%20ML%20observability/graphify-out/GRAPH_REPORT.md)**: A markdown audit of the graph, detailing the highly connected "god nodes," structural communities, and codebase insights.

---

## 🏗️ Monorepo Structure (June 2026 Migration)

The project has been reorganized into a clean monorepo structure with five logical domains:

```text
📁 Project Root/
│
├── 📂 ml/                           # Machine Learning Domain
│   ├── databricks/notebooks/        # End-to-end Databricks pipeline (6 notebooks)
│   │   ├── 01_TEPCO_Data_Ingestion
│   │   ├── 02_JMA_Weather_Scraping
│   │   ├── 03_Feature_Engineering
│   │   ├── 04_Model_Training
│   │   └── 05_Model_Serving_Setup
│   ├── training/                    # Training scripts & backtest utilities
│   ├── feature_engineering/         # Feature engineering & diurnal profiles
│   ├── models/                      # Model loading, registry, & baselines
│   ├── data/                        # Data loading & quality gates
│   ├── monitoring/                  # Drift detection & monitoring
│   └── utils/                       # Training utilities
│
├── 📂 app/                          # Application Domain
│   ├── backend/                     # FastAPI backend
│   │   ├── controllers/             # HTTP route handlers & auth guards
│   │   ├── services/                # Business logic & LangGraph orchestration
│   │   ├── infrastructure/          # APScheduler, MLflow, observability
│   │   ├── models/                  # SQLAlchemy ORM entities
│   │   ├── core/                    # Database, middleware, exceptions
│   │   ├── helpers/                 # Utilities
│   │   ├── scripts/                 # Data import utilities
│   │   └── views/                   # WTForms definitions
│   ├── frontend/                    # Frontend assets
│   │   ├── static/                  # Vanilla JS, CSS, Chart.js
│   │   └── templates/               # Jinja2 Bootstrap 5 views
│   ├── api_runners/                 # Application entry points
│   └── workers/                     # Background job workers
│
├── 📂 shared/                       # Shared Resources
│   ├── config/                      # Configuration files
│   │   ├── alembic.ini
│   │   ├── .env.example
│   │   └── schema.sql
│   ├── data/                        # Real TEPCO CSVs & model artifacts
│   └── migrations/                  # Alembic database migrations
│
├── 📂 tests/                        # Organized Test Suite
│   ├── unit/                        # Unit tests
│   │   ├── ml/                      # ML module tests
│   │   └── backend/                 # Backend service tests
│   ├── integration/                 # Integration tests
│   ├── e2e/                         # End-to-end tests
│   └── manual/                      # Manual test scripts
│
├── 📂 docs/                         # Documentation
│   ├── DATABRICKS_PIPELINE_SETUP.md
│   ├── TESTING_GUIDE.md
│   ├── MIGRATION_COMPLETE.md        # Migration documentation
│   └── DEVELOPER_SETUP_GUIDE.md     # New developer onboarding
│
└── [Root files: README.md, requirements.txt, .gitignore, etc.]
```

### Migration Notes
- **Migration Date**: June 20, 2026
- **Files Migrated**: 77 files organized into 5 domains
- **Import Paths**: All updated (see `docs/IMPORT_MAPPING.txt`)
- **Status**: ✅ Complete and validated

For detailed migration information, see:
- `MONOREPO_MIGRATION_AUDIT.md` - Initial audit
- `MIGRATION_COMPLETE.md` - Comprehensive migration report
- `docs/DEVELOPER_SETUP_GUIDE.md` - Setup instructions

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
Trains the LightGBM regressor using the multi-year real dataset, tracks experiments via MLflow, evaluates held-out test metrics ($R^2$, MAPE, MAE), and registers the model:
```powershell
python ml/training/train_electricity_model.py --csv shared/data/tepco_real_multiyear.csv
```
*(Note: GradientBoosting model was deprecated in June 2026 in favor of LightGBM due to 45%+ performance improvements. See `ARCHIVED_04_Model_Training_GradientBoosting` notebook for legacy implementation.)*

### 4. Run Application
Starts the FastAPI application and the background APScheduler:
```powershell
python app/api_runners/app.py
```

### 5. View MLflow Dashboard
To view experiment tracking and training metrics in your browser, open a new terminal, activate the venv, and run:
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
*(Note: If you are using Python 3.14+ and encounter an `ImportError` regarding `Traversable`, this is a known MLflow library bug. You can manually patch `.venv/Lib/site-packages/mlflow/assistant/skill_installer.py` to use `from importlib.resources.abc import Traversable` or downgrade to Python 3.13 until an official MLflow fix is released).*

---

## Quick Start

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app/api_runners/app.py
```

**For new developers**, see the comprehensive setup guide: `docs/DEVELOPER_SETUP_GUIDE.md`

### Live Application Views
Once the server is running, access the application in your browser:
- **Login**: http://127.0.0.1:5000/auth/login
- **Dashboard**: http://127.0.0.1:5000/auth/dashboard
- **Electricity Forecasts**: http://127.0.0.1:5000/auth/forecasts
- **ML Observability & Model Health**: http://127.0.0.1:5000/auth/observability

---

## Testing

Execute the test suite to verify structural integrity and core functionality:

```powershell
# Run all unit tests
pytest tests/unit/ -v

# Run ML-specific tests
pytest tests/unit/ml/ -v

# Run backend tests
pytest tests/unit/backend/ -v

# Run integration tests
pytest tests/integration/ -v

# Run E2E tests
pytest tests/e2e/ -v
```

For detailed testing documentation, see `docs/TESTING_GUIDE.md`

---

## Documentation Index

### Migration & Architecture
- **Migration Report**: `MIGRATION_COMPLETE.md` - Comprehensive monorepo migration documentation
- **Migration Audit**: `MONOREPO_MIGRATION_AUDIT.md` - Initial audit and planning
- **Import Mapping**: `IMPORT_MAPPING.txt` - Quick reference for import paths

### Guides & Setup
- **Developer Setup**: `docs/DEVELOPER_SETUP_GUIDE.md` - New developer onboarding
- **Data Management**: `docs/DATA_MANAGEMENT.md` - Data files, Git strategy, regeneration guide
- **Testing Guide**: `docs/TESTING_GUIDE.md` - Comprehensive testing documentation
- **Databricks Pipeline**: `docs/DATABRICKS_PIPELINE_SETUP.md` - Databricks notebook setup
- **Databricks Git Sync**: `ml/databricks/notebooks/README_GIT_SYNC.md` - Automatic Git synchronization for jobs
- **API Testing**: `docs/CURL_TESTS.md` - cURL examples for API testing

### Domain Documentation
- **ML Domain**: `ml/README.md` - Machine learning modules documentation
- **App Domain**: `app/README.md` - Application architecture
- **Shared Resources**: `shared/README.md` - Configuration and data
- **Tests**: `tests/README.md` - Test organization and structure
- **Data Inventory**: `shared/data/README.md` - Data sources and formats
- **Frontend Notes**: `app/frontend/README.md` - Frontend architecture

## External Data Sources
- **TEPCO Data**: [TEPCO Past Load Data](https://www4.tepco.co.jp/en/forecast/html/download_year-e.html)
- **JMA Weather**: [Japan Meteorological Agency Past Data](https://www.data.jma.go.jp/risk/obsdl/index.php)
