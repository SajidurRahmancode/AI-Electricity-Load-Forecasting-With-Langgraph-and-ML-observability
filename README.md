# âš¡ AI-Powered Electricity Load Forecasting App

A comprehensive Flask application for **electricity load forecasting driven by weather**, featuring a LangGraph-orchestrated ML forecast pipeline, ML observability, and structured day-card forecasts for 1â€“7 days.

![Forecast Dashboard](Weather.png)

### ðŸ“„ Capstone Deliverables
| Document | Description |
|---|---|
| [PROJECT_PROPOSAL.docx](PROJECT_PROPOSAL.docx) | Problem statement, proposed solution, AI approach, tech stack |
| [FINAL_REPORT.docx](FINAL_REPORT.docx) | Design decisions, AI workflow, results, metrics, conclusions |
| [docs/AI_METHODOLOGY.docx](docs/AI_METHODOLOGY.docx) | LangGraph agents pipeline, ML model technical deep-dive |

---

## ðŸŽ¯ Problem Statement

Accurate, multi-day electricity load forecasting, conditioned on weather and calendar effects, typically requires expensive commercial services or expert infrastructure â€” both inaccessible to individuals, small organisations, and resource-constrained operators across regions.

**This project solves one real-world problem:**
- **Electricity load forecasting gap**: No affordable, privacy-preserving, multi-day load forecast tool exists for general users, especially when paired with detailed weather context.

The solution is a fully local AI platform â€” no paid API subscriptions required for core functionality â€” that uses a LangGraph orchestration graph for the ML forecast pipeline.

### ðŸ‡¯ðŸ‡µ Why Japan-First Scope?

This capstone is intentionally scoped as **Japan-first**, not Japan-only.

- **Methodological validity**: Restricting initial model development to one geography reduces confounding climate and grid-policy variance, enabling cleaner evaluation.
- **Data quality and reproducibility**: Historical weather data is kept internally consistent and reproducible for audit.
- **MVP feasibility under local-compute constraints**: A single-region scope allows deep validation of the full pipeline (LangGraph, observability) within practical compute/time limits.
- **Transferable architecture**: The orchestration and API design are location-agnostic; scaling to additional countries is primarily a data onboarding and calibration task.

Scope boundary for this release: electricity load forecasts are generated from weather and calendar features, with degraded-mode fallbacks when model artifacts or data are missing.

---

## ðŸš€ Overview

This application combines traditional web development with modern AI technologies to provide intelligent electricity load forecasts. The system features:

- **ðŸ•¸ï¸ LangGraph Orchestration Graph**: 7-node pipeline with conditional routing (full model vs. degraded path), synthetic weather resolution, and trace events

- **🔐 Complete Authentication System**: Session-based auth, CSRF protection
- **ðŸ“Š ML Observability**: Per-request JSONL tracing, rolling p50/p95/p99 latency, success rate, fallback tracking
- **âš¡ Reliable Predictions**: Multi-layer fallbacks ensuring reliability
- **ðŸŽ¯ Structured Day Cards**: Server-side JSON parsing renders emoji day cards for every forecast length

## ðŸŒŸ Key Features

### Forecasting Capabilities
- **âš¡ Forecast Orchestration Graph**: LangGraph `StateGraph` wrapping all 7 `ForecastPipeline` stages as nodes â€” conditional routing (full model vs. degraded path), deterministic synthetic weather, and ML observability trace events
- **ðŸ”„ Degraded-Mode Fallbacks**: Heuristic/statistical baselines when model artifacts or weather inputs are unavailable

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
        E1[resolve_weather] --> E2[route_model_path]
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
- **ðŸ” `@require_auth` Decorator**: Single decorator replaces 21 copy-pasted session checks
- **ðŸ”‘ Password Hash Fix**: `String(256)` column prevents scrypt hash truncation that silently broke all logins
- **ðŸ›¡ï¸ CSRF**: Correct instance exemption applied to all API blueprints

### Observability & Infrastructure
- **ðŸ“ˆ ML Observability**: Per-request JSONL tracing with `trace_id`, latency, method, fallback flags
- **ðŸ“Š Live Metrics Endpoint**: Rolling p50/p95/p99 latency + success rate at `GET /api/monitoring/dashboard`
- **ðŸ“‹ Forecast Health Dashboard**: Business metrics (MAPE, RMSE, bias, high-load miss rate) with configurable alert thresholds, historical snapshots, and recency filtering (`max_age_hours`)
- **ðŸ—‚ï¸ Pydantic v2 Schemas**: Typed request/response validation
- **ðŸŒ Synthetic Weather Pipeline**: Deterministic, seasonally-aware weather generation (temp, humidity, cloud, rain, solar, wind) using sinusoidal variation â€” no external API dependency

### User Experience
- **ðŸƒ Structured Day Cards**: Every forecast (1â€“7 days) renders emoji + temperature + humidity + wind + confidence badge â€” never raw JSON
- **Modern UI**: Bootstrap 5 responsive design with agent insight panels
- **Method Selection**: Interactive dropdown for forecast configuration
- **Pipeline Trace Visualization**: Per-node timing bars, success/fail indicators, route decision and weather source badges
- **Detailed Results**: Per-day confidence levels, precipitation bars, analysis blocks

## ðŸ“‹ Prerequisites

### XAMPP Setup (MySQL Database)
1. **Download and install XAMPP** from [https://www.apachefriends.org/](https://www.apachefriends.org/)
2. **Start XAMPP Control Panel** as Administrator
3. **Start Apache and MySQL services** in XAMPP Control Panel
4. **Verify MySQL is running** - you should see "Running" status in green

### Database Setup (Local XAMPP MySQL)
```bash
# Install Python dependencies
pip install -r requirements.txt

# Start the app â€” tables are created automatically on first run
python app.py
```

**Manual Setup** (Alternative):
1. Open phpMyAdmin (click "Admin" button next to MySQL in XAMPP)
2. Create database `electricity_load_db`
3. Start the app â€” tables will be created automatically

## ðŸ—ï¸ Architecture & Project Structure

Database tables are created automatically on first run via `init_database.py` (runtime schema fallback).

```
ðŸ“ AI-Powered-Electricity-Load-Forecasting/
â”œâ”€â”€ ðŸ app.py                          # Main Flask application (factory pattern)
â”œâ”€â”€ âš™ï¸ .env                           # Configuration (create from template)
â”œâ”€â”€ ðŸ“‹ requirements.txt                # Python dependencies
â”œâ”€â”€ ðŸ“Š data/                          # Weather datasets & ML models (Japan Scope)
â”‚   â”œâ”€â”€ real_training_data.csv         # 35K-row real TEPCO demand + Open-Meteo weather
â”‚   â”œâ”€â”€ old_model/                     # Archived previous synthetic-trained model
â”‚   â””â”€â”€ Generated_electricity_load_...csv # Synthetic Japan load datasets (fallback)
â”œâ”€â”€ ðŸ“‘ docs/                          # Project Documentation & Methodology
â”‚   â””â”€â”€ AI_METHODOLOGY.docx            # Detailed LangGraph technical deep-dive
â”œâ”€â”€ ðŸ§ª experiments/                   # Notebooks and research scripts
â”œâ”€â”€ ðŸ“œ logs/                          # JSONL traces and app logs
â”œâ”€â”€ ðŸ”§ backend/                       # Backend (MVC architecture)
â”‚   â”œâ”€â”€ controllers/                   # â”€â”€ CONTROLLER LAYER â”€â”€
â”‚   â”‚   â”œâ”€â”€ __init__.py                # Blueprint registration hub + DI wiring
â”‚   â”‚   â”œâ”€â”€ auth_controller.py         # Template-rendering auth routes
â”‚   â”‚   â”œâ”€â”€ electricity_controller.py  # Electricity load model endpoints
â”‚   â”‚   â””â”€â”€ user_controller.py         # Auth/session & user management API
â”‚   â”œâ”€â”€ models/                        # â”€â”€ MODEL LAYER â”€â”€
â”‚   â”‚   â”œâ”€â”€ __init__.py                # Re-exports db + all model classes
â”‚   â”‚   â”œâ”€â”€ user.py, forecast.py
â”‚   â”œâ”€â”€ services/                      # â”€â”€ SERVICE LAYER â”€â”€
â”‚   â”‚   â”œâ”€â”€ electricity_model_service.py # GradientBoosting load forecasting
â”‚   â”‚   â”œâ”€â”€ forecast_orchestration_graph.py # LangGraph orchestration wrapper
â”‚   â”‚   â”œâ”€â”€ forecast_pipeline.py       # Staged ForecastPipeline
â”‚   â”‚   â””â”€â”€ primary_electricity_service.py # Primary model resolution
â”‚   â”œâ”€â”€ ml/                            # â”€â”€ ML / DATA PIPELINE LAYER â”€â”€
â”‚   â”‚   â”œâ”€â”€ artifact_loader.py, baseline_models.py, build_real_training_data.py
â”‚   â”‚   â”œâ”€â”€ data_loader.py, data_quality_gates.py, diurnal_profile.py
â”‚   â”‚   â”œâ”€â”€ drift_detection.py, electricity_feature_rows.py, event_detector.py
â”‚   â”‚   â”œâ”€â”€ feature_engineering.py, import_tepco_historical.py
â”‚   â”‚   â”œâ”€â”€ lag_hydration.py, model_registry.py, training_utils.py
â”‚   â”œâ”€â”€ infrastructure/                # â”€â”€ CROSS-CUTTING CONCERNS â”€â”€
â”‚   â”‚   â”œâ”€â”€ auth_guard.py              # @require_auth decorator
â”‚   â”‚   â”œâ”€â”€ ml_observability.py        # JSONL tracing + p99 metrics
â”‚   â”‚   â””â”€â”€ boot_hooks.py, holiday_calendar.py, logging_config.py
â”‚   â”œâ”€â”€ helpers/                       # â”€â”€ SHARED HELPERS â”€â”€
â”‚   â”‚   â”œâ”€â”€ auth_helpers.py, electricity_helpers.py
â”‚   â”‚   â”œâ”€â”€ forecast_helpers.py, utils.py
â”‚   â””â”€â”€ views/                         # â”€â”€ VIEW LAYER â”€â”€
â”‚       â””â”€â”€ forms.py                   # WTForms
â”œâ”€â”€ ðŸ’» frontend/                      # Jinja2/Bootstrap frontend
â”œâ”€â”€ ðŸ› ï¸ scripts/
â”‚   â””â”€â”€ check_migrations.sh           # Alembic migration drift check (CI / pre-commit)
â”œâ”€â”€ âš™ï¸ .pre-commit-config.yaml        # Pre-commit hooks (Alembic drift check)
â”œâ”€â”€ ðŸ§ª test_*.py                      # 14 test files (pytest)
â””â”€â”€ ðŸš start_app.ps1                  # One-click startup script (Windows)
```

## ðŸ› ï¸ Tech Stack

### Backend Technologies
- **ðŸ Flask 3.1.1**: Modern Python web framework
- **ðŸ—„ï¸ Flask-SQLAlchemy**: Object-Relational Mapping
- **ðŸ” Flask-JWT-Extended**: Token-based authentication
- **ðŸ›¡ï¸ Flask-WTF**: CSRF protection and forms
- **ðŸŒ Flask-CORS**: Cross-origin resource sharing
- **ðŸ’¾ MySQL + PyMySQL**: Database with XAMPP support

### AI & Machine Learning
- **ðŸ•¸ï¸ LangGraph**: Orchestration graph for the forecast pipeline
- **ðŸ“ˆ scikit-learn**: ML modeling and inference
- **ðŸ“Š Pandas + NumPy**: Data processing and analysis

### Frontend Technologies
- **ðŸŽ¨ Bootstrap 5**: Modern responsive framework
- **âš¡ Jinja2**: Server-side templating
- **ðŸ“± FontAwesome**: Professional icons
- **ðŸŽ¯ JavaScript ES6+**: Interactive functionality

### Infrastructure
- **ðŸ”Œ Pydantic v2**: Typed request/response schema validation
- **ðŸ  XAMPP**: Local MySQL development
- **ðŸ”§ Python-dotenv**: Environment configuration
- **ðŸ“ Logging + JSONL Tracing**: Per-request traces with `trace_id`, latency, method, and fallback flags

## ðŸš€ Quick Start Guide

### 1ï¸âƒ£ Environment Setup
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

### 2ï¸âƒ£ Database Initialization
```bash
# Start XAMPP MySQL, then create the database manually in phpMyAdmin:
#   CREATE DATABASE electricity_load_db;
# Tables are auto-created on first app start via init_database.py
```

### 3ï¸âƒ£ Configuration (Optional)
Create `.env` file in the **project root** (not `backend/.env`) for optional features:
```env
# Database (auto-configured for XAMPP)
DB_HOST=localhost
DB_PORT=3306
DB_NAME=electricity_load_db
DB_USER=root
DB_PASSWORD=

# LangGraph Orchestration (enabled â€” all electricity forecasts use the 7-node graph)
USE_LANGGRAPH_ORCHESTRATION=true
```

> **Important**: All configuration values must be in the **root `.env`** file. The app loads `load_dotenv()` from the project root â€” values in `backend/.env` are not auto-loaded.

### 4ï¸âƒ£ Launch Application
```bash
# Start Flask server
python app.py

# Server will be available at:
# ðŸŒ http://localhost:5000
# ðŸ”‘ Auth: http://localhost:5000/auth/login
# âš¡ Forecasts: http://localhost:5000/auth/forecasts
```

### Render Config Note (Deferred Local-Dev Debt)
- Local development is the primary workflow and uses XAMPP MySQL + root `.env`.
- `render.yaml` is retained as a legacy/optional cloud helper and may show editor schema warnings depending on VS Code YAML schemas.
- These warnings are currently non-blocking for local development and are tracked as deferred cleanup work rather than an immediate implementation blocker.

### 5ï¸âƒ£ Access Forecast Dashboard
1. **Register/Login** at `http://localhost:5000/auth/signup`
2. **Navigate to Forecast Dashboard** at `http://localhost:5000/auth/forecasts`
3. All forecasts use the **LangGraph orchestration graph** by default with per-node pipeline trace visualization

## ðŸŒ¤ï¸ Forecasting Modes

### ðŸ•¸ï¸ LangGraph Orchestration (Default)
- **7-node pipeline**: `resolve_weather` â†’ `route_model_path` â†’ `run_predictions` â†’ `aggregate_results` â†’ `extract_metrics` â†’ `classify_degradation` â†’ `build_response`
- **Conditional routing**: Full model vs. degraded path based on artifact availability
- **Synthetic weather**: Deterministic per-day weather via `backend.ml.synthetic_weather` â€” no external API

**Best for**: Standard electricity load forecasts with trace visibility

### âš¡ Direct Pipeline (Optional)
- **Minimal path**: Runs the `ForecastPipeline` without the graph wrapper
- **Same model outputs**: Produces the same response schema as orchestration

**Best for**: Minimal-dependency runs when orchestration is disabled

### ðŸ“Š Degraded Mode (Fallback)
- **Heuristic/statistical baselines**: Used when model artifacts or weather inputs are unavailable
- **Structured responses**: Returns the same day-card JSON schema

**Best for**: Reliable baseline when model artifacts or weather inputs are unavailable

## ðŸ›¡ï¸ Security & Authentication

### Session-Based Authentication
- **`@require_auth` Decorator**: Single decorator protects all authenticated routes â€” replaces 21 copy-pasted session checks
- **Secure Login/Logout**: Session management with Flask-Login
- **CSRF Protection**: Correct instance exemption applied per blueprint
- **Password Security**: scrypt hashing stored in `String(256)` column (previously truncated at 128, silently breaking all logins)
- **Route Protection**: Authentication required for all weather features and the monitoring dashboard

### API Security
- **Pydantic v2 Schemas**: All prediction requests validated with typed schemas before reaching the AI layer
- **Error Handling**: Secure error messages without information leakage
- **CORS Configuration**: Controlled cross-origin access

### Fault Isolation
- **Degraded-Mode Fallbacks**: Predictions degrade to heuristic/statistical baselines when artifacts or weather inputs are missing â€” errors do not surface as 500s

## ðŸ“Š API Endpoints

### Authentication Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET/POST | `/auth/login` | Login page & Process |
| GET/POST | `/auth/signup` | Registration page & Process |
| GET | `/auth/logout` | Logout user |
| GET | `/auth/dashboard` | User dashboard |
| GET | `/auth/forecasts` | Forecast dashboard interface |
| POST | `/api/auth/login-json` | JSON login that sets the Flask session |

### Forecast / Electricity Load API
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/forecast/electricity` | Electricity load forecast from weather + calendar features (alias for orchestrated endpoint) |
| POST | `/api/forecast/electricity-orchestrated` | LangGraph-orchestrated electricity forecast â€” always uses the 7-node orchestration graph with tracing |
| GET | `/api/electricity/model-status` | Electricity model availability |

All prediction endpoints accept:
```json
{ "location": "Tokyo", "days": 7 }
```
And return `forecast_days[]` â€” a pre-parsed array of day objects for direct card rendering.

### Monitoring & Analysis API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Application health check |


## ðŸš¨ Troubleshooting Guide

### MySQL Connection Issues
```bash
# Check XAMPP MySQL status
# âŒ XAMPP not running: Start MySQL service in XAMPP Control Panel
# âŒ Port 3306 busy: Check if another MySQL service is running
# âŒ Access denied: Verify credentials in .env file
# âŒ Database doesn't exist: Create it in phpMyAdmin, then restart the app

# Test connection manually
python -c "
import pymysql
try:
    conn = pymysql.connect(host='localhost', user='root', password='')
    print('âœ… MySQL connection successful')
    conn.close()
except Exception as e:
    print(f'âŒ MySQL connection failed: {e}')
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

## ðŸŽ¯ Development & Testing

### Running Tests
```bash
# Full evaluation pipeline
python test_eval_pipeline.py      # auth, validators, observability

# All pytest test files (14 test files)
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

## ðŸ”® Future Roadmap

### âœ… Completed (Febâ€“Apr 2026)
- **âœ… Extended Forecasts**: 1â€“7 day structured day cards
- **âœ… ML Observability**: JSONL tracing + rolling p50/p95/p99 metrics
- **âœ… Synthetic Weather Generator**: Replaced live scraping with a zero-dependency sinusoidal weather generator (`backend.ml.synthetic_weather`) â€” provides deterministic, seasonally-aware temp/humidity/solar/wind/rain/cloud per day, removing all external API maintenance overhead
- **âœ… Self-Bootstrap Lag Strategy**: Forward forecasts use earlier predictions as surrogate lag values for temporal coherence
- **âœ… Hard/Soft Degraded Tier Classification**: Only model-can't-run issues trigger degraded mode; lag-bootstrap and quantile-pack issues are informational
- **âœ… Regional Model Routing**: Per-region model artifacts with slug normalization and Windows path cache-key consistency
- **âœ… Drift Alerting**: State-machine drift alerter â€” fires on okâ†’critical transitions, webhook dispatch, per-region tracking, configurable alert history
- **âœ… Auto Actual-Load Ingestion**: APScheduler daily job fetching TEPCO demand data with synthetic diurnal fallback
- **âœ… Chart.js Hourly Load Chart**: Interactive line chart with gradient fill, avg reference line, and smart tick skipping replacing CSS bar chart
- **âœ… Horizon Comparison View**: Side-by-side 24h/48h/72h forecast with overlaid Chart.js line chart showing prediction confidence degradation
- **âœ… ForecastPipeline Extraction**: `predict_for_weather()` refactored into staged `ForecastPipeline` class with 9 independently testable methods
- **âœ… Alembic CI Migration Check**: Pre-commit hook + standalone script running `alembic check` to catch schema drift early
- **âœ… Forecast Orchestration Graph**: LangGraph `StateGraph` wrapping all `ForecastPipeline` stages as 7 orchestration nodes with conditional routing (full vs. degraded path), synthetic weather resolution, and ML observability trace integration. Enabled by default for all electricity forecasts
- **âœ… LangGraph-Only Electricity Forecasting**: All electricity forecasts run through the LangGraph 7-node orchestration graph by default, with per-node pipeline trace visualization showing timing bars, success/fail status, route decision, and weather source badges
- **âœ… MVC Refactoring**: Backend restructured from flat directory into clean Model-View-Controller pattern (controllers, models, services, ml, infrastructure, helpers, views)
- **âœ… Artifact Pinning**: Automated retrains are blocked from overwriting promoted model artifacts with worse models. `_check_artifact_pin()` compares MAE before allowing overwrite; `--force-overwrite` CLI flag bypasses the guard when intentional
- **âœ… Real TEPCO Data Training**: Production model retrained on 35,496 rows of real TEPCO hourly demand (2023-04 â†’ 2025-04) joined with synthetic weather. GradientBoosting achieves RÂ²=0.99, MAPE=1.53% â€” replacing the earlier synthetic-data RandomForest (RÂ²=0.92, MAPE=2.77%). Forward-features mode selects 21 predictive features; top drivers are demand lags (Lag_1H=49.8%, Lag_12H=37.9%)
- **âœ… ETL-Before-Retrain**: Drift-triggered retrains call `build_real_training_csv()` to rebuild `real_training_data.csv` from the latest actuals + synthetic weather data before training. Graceful fallback â€” if the DB has insufficient data (< 168 rows), retraining proceeds with the existing CSV on disk

### Drift Detection â†’ ETL â†’ Retrain Pipeline

```mermaid
flowchart TD
    A["APScheduler tick (every 60 min)"] --> B[evaluate_retrain_need]
    B --> C{Drift breaches?}
    C -->|No| Z1[No action â€” log and exit]
    C -->|Yes| D{Consecutive breaches >= threshold?}
    D -->|No| Z1
    D -->|Yes| E{Cooldown elapsed?}
    E -->|No| Z1
    E -->|Yes| F["build_real_training_csv() â€” ETL refresh"]

    F --> G{DB has >= 168 records?}
    G -->|Yes| H[Rebuild real_training_data.csv from DB]
    G -->|No| I[Skip ETL â€” use existing CSV on disk]

    H --> J[run_retrain_from_policy]
    I --> J

    J --> K[GradientBoosting train + quality gates]
    K --> L[Walk-forward backtesting]
    L --> M{Promotion gate â€” MAE pass?}
    M -->|Fail| Z2[Reject â€” keep current model]
    M -->|Pass| N{Artifact pin â€” new MAE <= existing?}
    N -->|Worse| Z2
    N -->|Better or equal| O["Save electricity_model.pkl"]
    O --> P[register_retrain_result â€” reset breach counter]
```

### Planned Features
- **ðŸŒ Multi-location Support**: Global weather predictions with location validation
- **ðŸŽ¨ Visualization**: Interactive temperature/precipitation charts
- **ðŸ“± Mobile App**: React Native companion app
- **ðŸ”” Alerts**: Custom weather threshold alerts
- **ðŸ“ˆ Analytics**: User prediction accuracy tracking dashboard
- **ðŸŒ API Gateway**: Public API with API-key authentication

### AI Enhancements
- **ðŸ§  Model Fine-tuning**: Domain-specific weather prediction LoRA adapters
- **ðŸ” Real-time Data**: Additional live weather API integration (OpenWeatherMap, etc.)
- **ðŸŽ¯ Location-specific Models**: Regional seasonal pattern learning
- **ðŸ“ Natural Language**: Conversational forecast queries via LangGraph

## ðŸ“œ License & Contributing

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

## ðŸ¤ Support & Community

### Getting Help
- **ðŸ“š Documentation**: Check this README for detailed information
- **ðŸ› Issues**: Report bugs via GitHub Issues
- **ðŸ’¬ Discussions**: Join GitHub Discussions for questions
- **ðŸ“§ Contact**: Reach out for collaboration opportunities

### Acknowledgments
- **LangGraph**: For orchestration graphs
- **scikit-learn**: For the ML forecasting pipeline
- **Flask Community**: For excellent web framework
- **Bootstrap**: For responsive UI components

---

**Made with â¤ï¸ using Flask, LangGraph, and ML tooling**



