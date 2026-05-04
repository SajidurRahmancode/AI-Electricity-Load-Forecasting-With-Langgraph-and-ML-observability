# ⚡ AI-Powered Electricity Load Forecasting App

A comprehensive Flask application for **electricity load forecasting driven by weather**, featuring a LangGraph-orchestrated ML forecast pipeline, rate limiting, prompt-injection protection, ML observability, and structured day-card forecasts for 1–7 days.

![Forecast Dashboard](Weather.png)

### 📄 Capstone Deliverables
| Document | Description |
|---|---|
| [PROJECT_PROPOSAL.docx](PROJECT_PROPOSAL.docx) | Problem statement, proposed solution, AI approach, tech stack |
| [FINAL_REPORT.docx](FINAL_REPORT.docx) | Design decisions, AI workflow, results, metrics, conclusions |
| [docs/AI_METHODOLOGY.docx](docs/AI_METHODOLOGY.docx) | LangGraph agents pipeline, ML model technical deep-dive |

---

## 🎯 Problem Statement

Accurate, multi-day electricity load forecasting, conditioned on weather and calendar effects, typically requires expensive commercial services or expert infrastructure — both inaccessible to individuals, small organisations, and resource-constrained operators across regions.

**This project solves one real-world problem:**
- **Electricity load forecasting gap**: No affordable, privacy-preserving, multi-day load forecast tool exists for general users, especially when paired with detailed weather context.

The solution is a fully local AI platform — no paid API subscriptions required for core functionality — that uses a LangGraph orchestration graph for the ML forecast pipeline.

### 🇯🇵 Why Japan-First Scope?

This capstone is intentionally scoped as **Japan-first**, not Japan-only.

- **Methodological validity**: Restricting initial model development to one geography reduces confounding climate and grid-policy variance, enabling cleaner evaluation.
- **Data quality and reproducibility**: Historical weather data is kept internally consistent and reproducible for audit.
- **MVP feasibility under local-compute constraints**: A single-region scope allows deep validation of the full pipeline (LangGraph, observability) within practical compute/time limits.
- **Transferable architecture**: The orchestration and API design are location-agnostic; scaling to additional countries is primarily a data onboarding and calibration task.

Scope boundary for this release: electricity load forecasts are generated from weather and calendar features, with degraded-mode fallbacks when model artifacts or data are missing.

---

## 🚀 Overview

This application combines traditional web development with modern AI technologies to provide intelligent electricity load forecasts. The system features:

- **🕸️ LangGraph Orchestration Graph**: 7-node pipeline with conditional routing (full model vs. degraded path), JMA retry logic, and trace events

- **�🔐 Complete Authentication System**: Session-based auth, CSRF protection, token-bucket rate limiting, prompt-injection protection
- **📊 ML Observability**: Per-request JSONL tracing, rolling p50/p95/p99 latency, success rate, fallback tracking
- **⚡ Reliable Predictions**: Multi-layer fallbacks ensuring reliability
- **🎯 Structured Day Cards**: Server-side JSON parsing renders emoji day cards for every forecast length

## 🌟 Key Features

### Forecasting Capabilities
- **⚡ Forecast Orchestration Graph**: LangGraph `StateGraph` wrapping all 7 `ForecastPipeline` stages as nodes — conditional routing (full model vs. degraded path), JMA retry logic (up to 2 retries), and ML observability trace events
- **🔄 Degraded-Mode Fallbacks**: Heuristic/statistical baselines when model artifacts or weather inputs are unavailable

### Electricity Forecast Request Flow

```mermaid
flowchart LR
    A[User Request] --> B{Auth + CSRF}
    B -->|Denied| X1[401 / 403]
    B -->|OK| C{Rate Limiter}
    C -->|Over limit| X2[429 Too Many Requests]
    C -->|OK| E[LangGraph Orchestration]

    subgraph E[LangGraph 7-Node StateGraph]
        direction TB
        E1[resolve_weather] -->|JMA fail & retries < 2| E1
        E1 --> E2[route_model_path]
        E2 -->|full_model| E3[run_predictions]
        E2 -->|degraded_path| E3
        E3 --> E4[aggregate_results]
        E4 --> E5[extract_metrics]
        E5 --> E6[classify_degradation]
        E6 --> E7[build_response]
    end

    E7 --> F[JSON Response + orchestration_trace]
```

### Security & Reliability
- **🔐 `@require_auth` Decorator**: Single decorator replaces 21 copy-pasted session checks
- **⏱️ Token Bucket Rate Limiter**: Anonymous 10 req/hr, authenticated 60 req/hr, RFC-compliant headers
- **🛡️ Prompt Injection Protection**: 18 block patterns, location sanitization
- **🔑 Password Hash Fix**: `String(256)` column prevents scrypt hash truncation that silently broke all logins
- **🛡️ CSRF**: Correct instance exemption applied to all API blueprints

### Observability & Infrastructure
- **📈 ML Observability**: Per-request JSONL tracing with `trace_id`, latency, method, fallback flags
- **📊 Live Metrics Endpoint**: Rolling p50/p95/p99 latency + success rate at `GET /api/monitoring/dashboard`
- **📋 Forecast Health Dashboard**: Business metrics (MAPE, RMSE, bias, high-load miss rate) with configurable alert thresholds, historical snapshots, and recency filtering (`max_age_hours`)
- **🗂️ Pydantic v2 Schemas**: Typed request/response validation
- **🌏 JMA Weather Pipeline**: Just-in-time Japan Meteorological Agency scraping with per-day feature extraction (temp interpolation, cloud cover, rain, solar, humidity estimation)

### User Experience
- **🃏 Structured Day Cards**: Every forecast (1–7 days) renders emoji + temperature + humidity + wind + confidence badge — never raw JSON
- **Modern UI**: Bootstrap 5 responsive design with agent insight panels
- **Method Selection**: Interactive dropdown for forecast configuration
- **Pipeline Trace Visualization**: Per-node timing bars, success/fail indicators, route decision and JMA source badges
- **Detailed Results**: Per-day confidence levels, precipitation bars, analysis blocks

## 📋 Prerequisites

### XAMPP Setup (MySQL Database)
1. **Download and install XAMPP** from [https://www.apachefriends.org/](https://www.apachefriends.org/)
2. **Start XAMPP Control Panel** as Administrator
3. **Start Apache and MySQL services** in XAMPP Control Panel
4. **Verify MySQL is running** - you should see "Running" status in green

### Database Setup (Local XAMPP MySQL)
```bash
# Install Python dependencies
pip install -r requirements.txt

# Start the app — tables are created automatically on first run
python app.py
```

**Manual Setup** (Alternative):
1. Open phpMyAdmin (click "Admin" button next to MySQL in XAMPP)
2. Create database `electricity_load_db`
3. Start the app — tables will be created automatically

## 🏗️ Architecture & Project Structure

Database tables are created automatically on first run via `init_database.py` (runtime schema fallback).

```
📁 AI-Powered-Electricity-Load-Forecasting/
├── 🐍 app.py                          # Main Flask application (factory pattern)
├── ⚙️ .env                           # Configuration (create from template)
├── 📋 requirements.txt                # Python dependencies
├── 📊 data/                          # Weather datasets & ML models (Japan Scope)
│   ├── real_training_data.csv         # 35K-row real TEPCO demand + Open-Meteo weather
│   ├── old_model/                     # Archived previous synthetic-trained model
│   └── Generated_electricity_load_...csv # Synthetic Japan load datasets (fallback)
├── 📑 docs/                          # Project Documentation & Methodology
│   └── AI_METHODOLOGY.docx            # Detailed LangGraph technical deep-dive
├── 🧪 experiments/                   # Notebooks and research scripts
├── 📜 logs/                          # JSONL traces and app logs
├── 🔧 backend/                       # Backend (MVC architecture)
│   ├── controllers/                   # ── CONTROLLER LAYER ──
│   │   ├── __init__.py                # Blueprint registration hub + DI wiring
│   │   ├── auth_controller.py         # Template-rendering auth routes
│   │   ├── auth_api_controller.py     # JWT auth API
│   │   ├── electricity_controller.py  # Electricity load model endpoints
│   │   ├── forecast_controller.py     # Forecast ingestion & health endpoints
│   │   ├── monitoring_controller.py   # Monitoring & audit endpoints
│   │   ├── scraper_controller.py      # JMA scraper endpoints
│   │   └── user_controller.py         # Auth/session & user management API
│   ├── models/                        # ── MODEL LAYER ──
│   │   ├── __init__.py                # Re-exports db + all model classes
│   │   ├── user.py, forecast.py, observability.py, scraper.py, actual_load.py
│   ├── services/                      # ── SERVICE LAYER ──
│   │   ├── electricity_model_service.py # GradientBoosting load forecasting
│   │   ├── forecast_orchestration_graph.py # LangGraph orchestration wrapper
│   │   ├── forecast_pipeline.py       # Staged ForecastPipeline
│   │   ├── jma_scraper_service.py     # JMA weather scraper
│   │   └── primary_electricity_service.py # Primary model resolution
│   ├── ml/                            # ── ML / DATA PIPELINE LAYER ──
│   │   ├── artifact_loader.py, baseline_models.py, build_real_training_data.py
│   │   ├── data_loader.py, data_quality_gates.py, diurnal_profile.py
│   │   ├── drift_detection.py, electricity_feature_rows.py, event_detector.py
│   │   ├── feature_engineering.py, import_tepco_historical.py
│   │   ├── lag_hydration.py, model_registry.py, training_utils.py
│   ├── infrastructure/                # ── CROSS-CUTTING CONCERNS ──
│   │   ├── auth_guard.py              # @require_auth decorator
│   │   ├── rate_limiter.py            # Token bucket rate limiter
│   │   ├── prompt_security.py         # Input validation + validators.py
│   │   ├── ml_observability.py        # JSONL tracing + p99 metrics
│   │   ├── drift_alerter.py           # Drift detection alerting state machine
│   │   ├── tepco_actual_load.py       # TEPCO actual-load fetch & synthetic fallback
│   │   ├── jma_weather_features.py    # JMA weather scraper → model feature pipeline
│   │   ├── boot_hooks.py, schedulers.py, holiday_calendar.py, logging_config.py
│   │   └── observability_drift.py, observability_retrain.py
│   ├── helpers/                       # ── SHARED HELPERS ──
│   │   ├── auth_helpers.py, electricity_helpers.py
│   │   ├── forecast_helpers.py, utils.py
│   └── views/                         # ── VIEW LAYER ──
│       └── forms.py                   # WTForms
├── 💻 frontend/                      # Jinja2/Bootstrap frontend
├── 🛠️ scripts/
│   └── check_migrations.sh           # Alembic migration drift check (CI / pre-commit)
├── ⚙️ .pre-commit-config.yaml        # Pre-commit hooks (Alembic drift check)
├── 🧪 test_*.py                      # 28 test files (pytest)
└── 🐚 start_app.ps1                  # One-click startup script (Windows)
```

## 🛠️ Tech Stack

### Backend Technologies
- **🐍 Flask 3.1.1**: Modern Python web framework
- **🗄️ Flask-SQLAlchemy**: Object-Relational Mapping
- **🔐 Flask-JWT-Extended**: Token-based authentication
- **🛡️ Flask-WTF**: CSRF protection and forms
- **🌐 Flask-CORS**: Cross-origin resource sharing
- **💾 MySQL + PyMySQL**: Database with XAMPP support

### AI & Machine Learning
- **🕸️ LangGraph**: Orchestration graph for the forecast pipeline
- **📈 scikit-learn**: ML modeling and inference
- **📊 Pandas + NumPy**: Data processing and analysis

### Frontend Technologies
- **🎨 Bootstrap 5**: Modern responsive framework
- **⚡ Jinja2**: Server-side templating
- **📱 FontAwesome**: Professional icons
- **🎯 JavaScript ES6+**: Interactive functionality

### Infrastructure
- **🔌 Pydantic v2**: Typed request/response schema validation
- **🏠 XAMPP**: Local MySQL development
- **🔧 Python-dotenv**: Environment configuration
- **📝 Logging + JSONL Tracing**: Per-request traces with `trace_id`, latency, method, and fallback flags

## 🚀 Quick Start Guide

### 1️⃣ Environment Setup
```bash
# Clone the repository
git clone <repository-url>
cd Flask-Weather-Prediction-App

# Create virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### 2️⃣ Database Initialization
```bash
# Start XAMPP MySQL, then create the database manually in phpMyAdmin:
#   CREATE DATABASE electricity_load_db;
# Tables are auto-created on first app start via init_database.py
```

### 3️⃣ Configuration (Optional)
Create `.env` file in the **project root** (not `backend/.env`) for optional features:
```env
# Database (auto-configured for XAMPP)
DB_HOST=localhost
DB_PORT=3306
DB_NAME=electricity_load_db
DB_USER=root
DB_PASSWORD=

# LangGraph Orchestration (enabled — all electricity forecasts use the 7-node graph)
USE_LANGGRAPH_ORCHESTRATION=true

# JMA scope controls (optional)
# Force scraper scope to Tokyo only
JMA_SCRAPER_SCOPE=tokyo_only
# Strict location mapping: when true, only Tokyo-style matches are accepted
JMA_STRICT_LOCATION_MATCH=false
```

> **Important**: All configuration values must be in the **root `.env`** file. The app loads `load_dotenv()` from the project root — values in `backend/.env` are not auto-loaded.

### 4️⃣ Launch Application
```bash
# Start Flask server
python app.py

# Server will be available at:
# 🌐 http://localhost:5000
# 🔑 Auth: http://localhost:5000/auth/login
# ⚡ Forecasts: http://localhost:5000/auth/forecasts
```

### Render Config Note (Deferred Local-Dev Debt)
- Local development is the primary workflow and uses XAMPP MySQL + root `.env`.
- `render.yaml` is retained as a legacy/optional cloud helper and may show editor schema warnings depending on VS Code YAML schemas.
- These warnings are currently non-blocking for local development and are tracked as deferred cleanup work rather than an immediate implementation blocker.

### 5️⃣ Access Forecast Dashboard
1. **Register/Login** at `http://localhost:5000/auth/signup`
2. **Navigate to Forecast Dashboard** at `http://localhost:5000/auth/forecasts`
3. All forecasts use the **LangGraph orchestration graph** by default with per-node pipeline trace visualization

## 🌤️ Forecasting Modes

### 🕸️ LangGraph Orchestration (Default)
- **7-node pipeline**: `resolve_weather` → `route_model_path` → `run_predictions` → `aggregate_results` → `extract_metrics` → `classify_degradation` → `build_response`
- **Conditional routing**: Full model vs. degraded path based on artifact availability and weather quality
- **Trace visibility**: Per-node timing and route decision in `orchestration_trace`

**Best for**: Standard electricity load forecasts with trace visibility

### ⚡ Direct Pipeline (Optional)
- **Minimal path**: Runs the `ForecastPipeline` without the graph wrapper
- **Same model outputs**: Produces the same response schema as orchestration

**Best for**: Minimal-dependency runs when orchestration is disabled

### 📊 Degraded Mode (Fallback)
- **Heuristic/statistical baselines**: Used when model artifacts or weather inputs are unavailable
- **Structured responses**: Returns the same day-card JSON schema

**Best for**: Reliable baseline when model artifacts or weather inputs are unavailable

## 🛡️ Security & Authentication

### Session-Based Authentication
- **`@require_auth` Decorator**: Single decorator protects all authenticated routes — replaces 21 copy-pasted session checks
- **Secure Login/Logout**: Session management with Flask-Login
- **CSRF Protection**: Correct instance exemption applied per blueprint
- **Password Security**: scrypt hashing stored in `String(256)` column (previously truncated at 128, silently breaking all logins)
- **Route Protection**: Authentication required for all weather features and the monitoring dashboard

### API Security
- **Token Bucket Rate Limiter**: Anonymous 10 req/hr, authenticated 60 req/hr. Returns `429 Too Many Requests` with RFC-compliant `Retry-After` and `X-RateLimit-*` headers
- **Prompt Injection Protection**: 18 block patterns catch `ignore all previous instructions`, jailbreak attempts, system-prompt leaks, and role-play attacks. Location fields are sanitised before reaching the AI layer
- **Pydantic v2 Schemas**: All prediction requests validated with typed schemas before reaching the AI layer
- **Error Handling**: Secure error messages without information leakage
- **CORS Configuration**: Controlled cross-origin access

### Fault Isolation
- **Degraded-Mode Fallbacks**: Predictions degrade to heuristic/statistical baselines when artifacts or weather inputs are missing — errors do not surface as 500s

## 📊 API Endpoints

### Authentication Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/auth/login` | Login page |
| POST | `/auth/login` | Process login |
| GET | `/auth/signup` | Registration page |
| POST | `/auth/signup` | Process registration |
| GET | `/auth/logout` | Logout user |
| GET | `/auth/dashboard` | User dashboard |
| GET | `/auth/forecasts` | Forecast dashboard interface |

### Forecast / Electricity Load API
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/forecast/electricity` | Electricity load forecast from weather + calendar features (uses LangGraph orchestration by default) |
| POST | `/api/forecast/electricity-orchestrated` | LangGraph-orchestrated electricity forecast — always uses the 7-node orchestration graph with tracing |
| POST | `/api/forecast/actual-load` | Deterministic forecast feedback ingestion (`forecast_id` or composite key) |
| GET | `/api/forecast/health` | Forecast quality metrics, alert flags, and historical snapshots |
| GET | `/api/forecast/alert-config` | Drift alerting configuration and recent alert history |

### Electricity Model API
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/electricity/predict` | Direct electricity model prediction |
| GET | `/api/electricity/model-status` | Electricity model availability and metadata |

All prediction endpoints accept:
{ "location": "Tokyo", "timeframe": 7 }
```
And return `forecast_days[]` — a pre-parsed array of day objects for direct card rendering.

### Service Principal Ingestion (Feedback Loop)

Service-to-service clients should use scoped JWTs and replay-safe headers when calling
`POST /api/forecast/actual-load`.

1. Issue a token as an admin via `POST /api/auth/service-token` with scope `actual-load:ingest`.
2. Submit feedback with service JWT and required headers:
  - `Authorization: Bearer <service_jwt>`
  - `X-Service-Nonce: <unique-request-id>`
  - `X-Service-Timestamp: <unix-seconds-or-ISO8601>`
3. Include one deterministic resolver strategy in payload:
  - `forecast_id`, or
  - (`region`, `forecast_datetime`, `horizon_hours`).

Replay and rate-limit behavior:
- Reused nonce in active replay window: `409`
- Timestamp outside replay window: `401`
- Missing scope: `403`
- Service ingestion rate limit exceeded: `429`

### Monitoring & Analysis API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/monitoring/dashboard` | **Live p50/p95/p99 latency + success metrics** |
| GET | `/api/electricity/model-status` | Electricity model availability |
| GET | `/health` | Application health check |

### JMA Scraper API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/scraper/status` | Scraper job status |
| POST | `/api/scraper/run-now` | Trigger manual scraper run |
| GET | `/api/scraper/latest/<prefecture>` | Latest scraped data for a prefecture |
| GET | `/api/scraper/prefectures` | List of available prefectures |

## 🚨 Troubleshooting Guide

### MySQL Connection Issues
```bash
# Check XAMPP MySQL status
# ❌ XAMPP not running: Start MySQL service in XAMPP Control Panel
# ❌ Port 3306 busy: Check if another MySQL service is running
# ❌ Access denied: Verify credentials in .env file
# ❌ Database doesn't exist: Create it in phpMyAdmin, then restart the app

# Test connection manually
python -c "
import pymysql
try:
    conn = pymysql.connect(host='localhost', user='root', password='')
    print('✅ MySQL connection successful')
    conn.close()
except Exception as e:
    print(f'❌ MySQL connection failed: {e}')
"
```

### Common Fixes
```bash
# Reset everything (nuclear option)
# 1. Stop Flask application
# 2. Drop electricity_load_db database in phpMyAdmin
# 3. Recreate the database in phpMyAdmin
# 4. Run: python app.py (tables auto-created on start)

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall --no-cache-dir

# Check logs for detailed error information
# Logs are printed to console with detailed service status
```

## 🎯 Development & Testing

### Running Tests
```bash
# Full evaluation pipeline
python test_eval_pipeline.py      # auth, rate limiter, prompt security,
                                  # validators, observability

# All pytest test files (28 test files)
python -m pytest --ignore=e2e_live_test.py -v

# Manual API testing (requires login cookie)
curl -X POST http://localhost:5000/api/forecast/electricity \
  -H "Content-Type: application/json" \
  -d '{"location": "Tokyo", "days": 7}' \
  -b cookies.txt
```

### Development Mode
```bash
# Enable Flask debug mode
export FLASK_ENV=development  # Linux/Mac
set FLASK_ENV=development     # Windows

# Debug logging
export FLASK_DEBUG=1
python app.py  # Will show detailed debug information
```

### Adding New Features
```bash
# Backend development
# 1. Add routes in the relevant backend/controllers/*_controller.py module
# 2. Register new controllers in backend/controllers/__init__.py if adding a new domain
# 3. Add services in backend/services/ or a new service file
# 4. Update models in backend/models/ if needed

# Frontend development
# 1. Update templates in frontend/templates/
# 2. Add styling in frontend/static/css/
# 3. Add JavaScript in frontend/static/js/
```

## 🔮 Future Roadmap

### ✅ Completed (Feb–Apr 2026)
- **✅ Extended Forecasts**: 1–7 day structured day cards
- **✅ Rate Limiting + Prompt Security**: Token bucket + 18-pattern injection protection
- **✅ ML Observability**: JSONL tracing + rolling p50/p95/p99 metrics
- **✅ JMA Weather Integration**: Live JMA scraping → model features (temp, humidity, cloud, rain, solar) with per-day interpolation
- **✅ Self-Bootstrap Lag Strategy**: Forward forecasts use earlier predictions as surrogate lag values for temporal coherence
- **✅ Forecast Health Dashboard**: Business metrics (MAPE, bias, high-load miss rate), alert thresholds, historical snapshots, and recency filtering
- **✅ Actual-Load Feedback Loop**: Deterministic ingestion via `forecast_id` or composite key with replay/rate-limit guards
- **✅ Hard/Soft Degraded Tier Classification**: Only model-can't-run issues trigger degraded mode; lag-bootstrap and quantile-pack issues are informational
- **✅ Regional Model Routing**: Per-region model artifacts with slug normalization and Windows path cache-key consistency
- **✅ Drift Alerting**: State-machine drift alerter — fires on ok→critical transitions, webhook dispatch, per-region tracking, configurable alert history
- **✅ Auto Actual-Load Ingestion**: APScheduler daily job fetching TEPCO demand data with synthetic diurnal fallback
- **✅ Chart.js Hourly Load Chart**: Interactive line chart with gradient fill, avg reference line, and smart tick skipping replacing CSS bar chart
- **✅ Horizon Comparison View**: Side-by-side 24h/48h/72h forecast with overlaid Chart.js line chart showing prediction confidence degradation
- **✅ ForecastPipeline Extraction**: `predict_for_weather()` refactored into staged `ForecastPipeline` class with 9 independently testable methods
- **✅ Alembic CI Migration Check**: Pre-commit hook + standalone script running `alembic check` to catch schema drift early
- **✅ Forecast Orchestration Graph**: LangGraph `StateGraph` wrapping all `ForecastPipeline` stages as 7 orchestration nodes with conditional routing (full vs. degraded path), JMA retry edges, and ML observability trace integration. Enabled by default for all electricity forecasts
- **✅ LangGraph-Only Electricity Forecasting**: All electricity forecasts run through the LangGraph 7-node orchestration graph by default, with per-node pipeline trace visualization showing timing bars, success/fail status, route decision, and JMA source badges
- **✅ MVC Refactoring**: Backend restructured from flat directory into clean Model-View-Controller pattern (controllers, models, services, ml, infrastructure, helpers, views)
- **✅ Artifact Pinning**: Automated retrains are blocked from overwriting promoted model artifacts with worse models. `_check_artifact_pin()` compares MAE before allowing overwrite; `--force-overwrite` CLI flag bypasses the guard when intentional
- **✅ Real TEPCO Data Training**: Production model retrained on 35,496 rows of real TEPCO hourly demand (2023-04 → 2025-04) joined with Open-Meteo weather. GradientBoosting achieves R²=0.99, MAPE=1.53% — replacing the earlier synthetic-data RandomForest (R²=0.92, MAPE=2.77%). Forward-features mode selects 21 predictive features; top drivers are demand lags (Lag_1H=49.8%, Lag_12H=37.9%)
- **✅ ETL-Before-Retrain**: Drift-triggered retrains now call `build_real_training_csv()` to rebuild `real_training_data.csv` from the latest scraped TEPCO actuals + JMA weather in the database before training. Graceful fallback — if the DB has insufficient data (< 168 rows), retraining proceeds with the existing CSV on disk

### Drift Detection → ETL → Retrain Pipeline

```mermaid
flowchart TD
    A["APScheduler tick (every 60 min)"] --> B[evaluate_retrain_need]
    B --> C{Drift breaches?}
    C -->|No| Z1[No action — log and exit]
    C -->|Yes| D{Consecutive breaches >= threshold?}
    D -->|No| Z1
    D -->|Yes| E{Cooldown elapsed?}
    E -->|No| Z1
    E -->|Yes| F["build_real_training_csv() — ETL refresh"]

    F --> G{DB has >= 168 records?}
    G -->|Yes| H[Rebuild real_training_data.csv from DB]
    G -->|No| I[Skip ETL — use existing CSV on disk]

    H --> J[run_retrain_from_policy]
    I --> J

    J --> K[GradientBoosting train + quality gates]
    K --> L[Walk-forward backtesting]
    L --> M{Promotion gate — MAE pass?}
    M -->|Fail| Z2[Reject — keep current model]
    M -->|Pass| N{Artifact pin — new MAE <= existing?}
    N -->|Worse| Z2
    N -->|Better or equal| O["Save electricity_model.pkl"]
    O --> P[register_retrain_result — reset breach counter]
```

### Planned Features
- **🌍 Multi-location Support**: Global weather predictions with location validation
- **🎨 Visualization**: Interactive temperature/precipitation charts
- **📱 Mobile App**: React Native companion app
- **🔔 Alerts**: Custom weather threshold alerts
- **📈 Analytics**: User prediction accuracy tracking dashboard
- **🌐 API Gateway**: Public API with API-key authentication

### AI Enhancements
- **🧠 Model Fine-tuning**: Domain-specific weather prediction LoRA adapters
- **🔍 Real-time Data**: Additional live weather API integration (OpenWeatherMap, etc.)
- **🎯 Location-specific Models**: Regional seasonal pattern learning
- **📝 Natural Language**: Conversational forecast queries via LangGraph

## 📜 License & Contributing

### License
This project is licensed under the MIT License. See LICENSE file for details.

### Contributing
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 for Python code
- Add type hints for new functions
- Include comprehensive logging
- Write tests for new features
- Update documentation for API changes

## 🤝 Support & Community

### Getting Help
- **📚 Documentation**: Check this README for detailed information
- **🐛 Issues**: Report bugs via GitHub Issues
- **💬 Discussions**: Join GitHub Discussions for questions
- **📧 Contact**: Reach out for collaboration opportunities

### Acknowledgments
- **LangGraph**: For orchestration graphs
- **scikit-learn**: For the ML forecasting pipeline
- **Flask Community**: For excellent web framework
- **Bootstrap**: For responsive UI components

---

**Made with ❤️ using Flask, LangGraph, and ML tooling**

