# ⚡ AI-Powered Electricity Load Forecasting App

A comprehensive Flask application for **electricity load forecasting driven by weather**, featuring a LangGraph 5-agent multi-agent system, Qwen3-14B local LLM via LM Studio, circuit breakers, rate limiting, prompt-injection protection, ML observability, and structured day-card forecasts for 3–14 days.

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

The solution is a fully local AI platform — no paid API subscriptions required for core functionality — that uses a LangGraph multi-agent system.

### 🇯🇵 Why Japan-First Scope?

This capstone is intentionally scoped as **Japan-first**, not Japan-only.

- **Methodological validity**: Restricting initial model development to one geography reduces confounding climate and grid-policy variance, enabling cleaner evaluation.
- **Data quality and reproducibility**: Historical weather data is kept internally consistent and reproducible for audit.
- **MVP feasibility under local-compute constraints**: A single-region scope allows deep validation of the full pipeline (LangGraph, local LLM, observability) within practical compute/time limits.
- **Transferable architecture**: The orchestration and API design are location-agnostic; scaling to additional countries is primarily a data onboarding and calibration task.

Scope boundary for this release: electricity load forecasts are generated from weather and calendar features, with local-first LM Studio inference and Groq cloud fallback when configured.

---

## 🚀 Overview

This application combines traditional web development with modern AI technologies to provide intelligent electricity load forecasts. The system features:

- **🕸️ LangGraph Multi-Agent System**: 5 specialized AI agents (Data Collector → Pattern Analyzer → Meteorologist → Confidence Assessor → Prediction Generator) collaborate for load-aware forecast quality
- **🧠 Qwen3-14B Local LLM**: Chain-of-thought JSON forecasting via LM Studio — 3–14 day structured day cards, all AI-generated

- **�🔐 Complete Authentication System**: Session-based auth, CSRF protection, token-bucket rate limiting, prompt-injection protection
- **🛡️ Circuit Breakers**: Fault isolation for LM Studio, LangGraph, and Ensemble services
- **📊 ML Observability**: Per-request JSONL tracing, rolling p50/p95/p99 latency, success rate, fallback tracking
- **⚡ Real-time Predictions**: WebSocket agent monitoring + multi-layer fallbacks ensuring reliability
- **🎯 Structured Day Cards**: Server-side JSON parsing renders emoji day cards for every forecast length

## 🌟 Key Features

### Forecasting Capabilities
- **🕸️ LangGraph 5-Agent Pipeline**: Data Collector → Pattern Analyzer → Meteorologist → Confidence Assessor → Prediction Generator, coordinated by LangGraph state machines
- **⚡ Forecast Orchestration Graph**: LangGraph `StateGraph` wrapping all 7 `ForecastPipeline` stages as nodes — conditional routing (full model vs. degraded path), JMA retry logic (up to 2 retries), per-node WebSocket broadcasting, and ML observability trace events. Bridges the LLM weather analysis and numerical ML inference under one orchestration layer
- **🧠 Qwen3-14B CoT Forecasting**: Structured JSON output with scaled `max_tokens` and timeout per day count (3d=90s, 7d=146s, 10d=180s, 14d=225s)
- **🗂️ KV Cache Management**: `clear_prompt_cache()` erases LM Studio slots before large requests, preventing generation stalls from cache pressure
- **🔄 Graceful Multi-Layer Fallbacks**: Qwen3 CoT → Gemini → Groq Cloud → Statistical baseline (always returns structured day cards)

### Electricity Forecast Request Flow

```mermaid
flowchart LR
    A[User Request] --> B{Auth + CSRF}
    B -->|Denied| X1[401 / 403]
    B -->|OK| C{Rate Limiter}
    C -->|Over limit| X2[429 Too Many Requests]
    C -->|OK| D{Circuit Breaker}
    D -->|Open| X3[Degraded Fallback]
    D -->|Closed| E[LangGraph Orchestration]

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
- **🔌 Circuit Breakers**: 3 named breakers (LM Studio, LangGraph, Ensemble) — open circuits return immediately instead of blocking
- **🔑 Password Hash Fix**: `String(256)` column prevents scrypt hash truncation that silently broke all logins
- **🛡️ CSRF**: Correct instance exemption applied to all API blueprints

### Observability & Infrastructure
- **📈 ML Observability**: Per-request JSONL tracing with `trace_id`, latency, method, fallback flags
- **📊 Live Metrics Endpoint**: Rolling p50/p95/p99 latency + success rate at `GET /api/monitoring/dashboard`
- **📋 Forecast Health Dashboard**: Business metrics (MAPE, RMSE, bias, high-load miss rate) with configurable alert thresholds, historical snapshots, and recency filtering (`max_age_hours`)
- **🌐 WebSocket Agent Monitor**: Real-time LangGraph agent progress streamed to frontend via Flask-SocketIO
- **🗂️ Pydantic v2 Schemas**: Typed request/response validation
- **🌏 JMA Weather Pipeline**: Just-in-time Japan Meteorological Agency scraping with per-day feature extraction (temp interpolation, cloud cover, rain, solar, humidity estimation)

### User Experience
- **🃏 Structured Day Cards**: Every forecast (3–14 days) renders emoji + temperature + humidity + wind + confidence badge — never raw JSON
- **Modern UI**: Bootstrap 5 responsive design with agent insight panels
- **Method Selection**: Interactive dropdown covering all 9 prediction endpoints
- **Real-time Feedback**: WebSocket-powered agent status updates during LangGraph predictions
- **Detailed Results**: Per-day confidence levels, precipitation bars, analysis blocks

## 📋 Prerequisites

### XAMPP Setup (MySQL Database)
1. **Download and install XAMPP** from [https://www.apachefriends.org/](https://www.apachefriends.org/)
2. **Start XAMPP Control Panel** as Administrator
3. **Start Apache and MySQL services** in XAMPP Control Panel
4. **Verify MySQL is running** - you should see "Running" status in green

### LM Studio Setup (Optional - for Local LLM)
1. **Download LM Studio** from [https://lmstudio.ai/](https://lmstudio.ai/)
2. **Install Qwen3-14B** (`qwen/qwen3-14b`) — the model the app is optimised for. Alternatives: Qwen2.5-14B, Mistral-7B
3. **Start the Local Server** in LM Studio
4. **Configure API endpoint** at `http://127.0.0.1:1234` (default)
5. **Recommended RAM**: 16 GB+ for Qwen3-14B; 8 GB minimum for Qwen2.5-7B
6. **Groq Cloud Fallback**: If LM Studio is not reachable but `GROQ_API_KEY` is set, all "Local LLM" features automatically route through Groq Cloud instead of falling back to pure statistical predictions

### Google AI API (Optional - for Gemini AI)
1. **Get API Key** from [Google AI Studio](https://makersuite.google.com/app/apikey)
2. **Create .env file** and add: `GEMINI_API_KEY=your_api_key_here`
3. **Enhanced predictions** will use Gemini for advanced reasoning

### Database Setup (Local XAMPP MySQL)
**Automatic Setup** (Recommended):
```bash
# Install Python dependencies
pip install -r requirements.txt

# Run automatic database setup
python setup_database.py
```

**Manual Setup** (Alternative):
1. Open phpMyAdmin (click "Admin" button next to MySQL in XAMPP)
2. Create database `electricity_load_db`
3. Tables will be created automatically on first run

The setup script will:
- Create the database `electricity_load_db` automatically
- Initialize all required tables
- Test MySQL connection
- Load historical weather-driver data used by load forecasting
- Provide troubleshooting tips if issues occur

## 🏗️ Architecture & Project Structure

Three separate DB initialization scripts exist: `setup_database.py` (Main CLI interface), `init_database.py` (Runtime schema fallback), `create_db.py` (Raw creation script). Run `setup_database.py` for all standard project setups.

```
📁 AI-Powered-Electricity-Load-Forecasting/
├── 🐍 app.py                          # Main Flask application
├── ⚙️ .env                           # Configuration (create from template)
├── 🗃️ setup_database.py              # Automated MySQL setup
├── 📋 requirements.txt                # Python dependencies
├── 📊 data/                          # Weather datasets & ML models (Japan Scope)
│   ├── real_training_data.csv         # 35K-row real TEPCO demand + Open-Meteo weather
│   ├── old_model/                     # Archived previous synthetic-trained model
│   └── Generated_electricity_load_...csv # Synthetic Japan load datasets (fallback)
├── 📑 docs/                          # Project Documentation & Methodology
│   └── AI_METHODOLOGY.docx            # Detailed LangGraph technical deep-dive
├── 🧪 experiments/                   # Notebooks and research scripts
├── 📜 logs/                          # JSONL traces and app logs
├── 🔧 backend/                       # Backend services (Modular AI architecture)
│   ├── 🌐 routes.py                  # Route coordinator & shared helpers
│   ├── 🌐 routes_forecast.py         # Forecast ingestion & health endpoints
│   ├── 🌐 routes_weather.py          # Weather prediction endpoints
│   ├── 🌐 routes_electricity.py      # Electricity load model endpoints
│   ├── 🌐 routes_auth_user.py        # Auth/session & user management endpoints
│   ├── 🌐 routes_monitoring.py       # Monitoring & audit endpoints
│   ├── 🌐 routes_scraper.py          # JMA scraper endpoints
│   ├── 🔐 auth.py                    # Authentication system
│   ├── 🛡️ auth_guard.py             # @require_auth decorator
│   ├── ⏱️ rate_limiter.py           # Token bucket rate limiter
│   ├── 🔒 prompt_security.py        # Input validation (delegates to validators.py)
│   ├── 🔌 circuit_breaker.py        # 3-service circuit breakers
│   ├── 📈 ml_observability.py       # JSONL tracing + p99 metrics
│   ├── 🗂️ models.py                 # Database models
│   ├── 🌤️ weather_service.py         # Forecast orchestration service (load + weather context)
│   ├── 🕸️ langgraph_service.py      # LangGraph 5-agent pipeline
│   ├── 🏠 lmstudio_service.py        # Local LLM + cache management
│   ├── ⚡ electricity_model_service.py # GradientBoosting load forecasting (real TEPCO data, self-bootstrap lag strategy)
│   ├── 🔗 forecast_pipeline.py       # Staged ForecastPipeline extracted from predict_for_weather()
│   ├── 🕸️ forecast_orchestration_graph.py # LangGraph orchestration wrapper for ML forecast pipeline
│   ├── 🌏 jma_weather_features.py    # JMA weather scraper → model feature pipeline
│   ├── 🚨 drift_alerter.py           # Drift detection alerting state machine
│   ├── 📡 tepco_actual_load.py       # TEPCO actual-load fetch & synthetic fallback
│   ├── 🎭 ensemble_service.py        # Weighted weather/load voting
│   ├── 📋 model_registry.py          # Regional model path resolution & slug normalization
│   └── 🔌 websocket_service.py       # Progress streaming for agents
├── 💻 frontend/                      # Jinja2/Bootstrap frontend
├── 🛠️ scripts/
│   └── check_migrations.sh           # Alembic migration drift check (CI / pre-commit)
├── ⚙️ .pre-commit-config.yaml        # Pre-commit hooks (Alembic drift check)
├── 🧪 test_eval_pipeline.py          # 64-test security/ML suite
├── 🧪 test_forecast_orchestration_graph.py # 4-test LangGraph orchestration graph (contract, retry, routing, service entrypoint)
├── 🧪 test_forecast_orchestration_routes.py # 3-test orchestrated endpoint routing & env flag integration
├── 🧪 test_forecast_pipeline.py      # 31-test ForecastPipeline stage-level unit tests
├── 🧪 test_prediction_horizons.py    # 20-test 24h/48h/72h prediction integration tests
├── 🧪 test_forecast_health_endpoints.py # 10-test forecast health & actual-load ingestion
├── 🧪 test_jma_weather_features.py   # 23-test JMA weather feature pipeline
├── 🧪 test_drift_alerter.py          # 18-test drift alerting state machine
├── 🧪 test_tepco_actual_load.py      # 14-test TEPCO fetch & synthetic fallback
├── 🧪 test_electricity_model.py       # 26-test production model artifact & prediction validation
├── 🧪 test_frontend_smoke.py         # 12-test frontend Chart.js & template hygiene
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
- **🕸️ LangGraph**: Multi-agent state machine orchestration
- **🧠 LangChain**: Advanced LLM orchestration with conversation memory
- **🤖 Qwen3-14B via LM Studio**: Local CoT JSON forecasting, `/no_think` optimised
- **☁️ Groq Cloud Fallback**: Llama-3.3-70B via OpenAI-compatible API, auto-used when LM Studio is offline (e.g. on Render)
- **🤖 Google Generative AI**: Cloud-based intelligence (optional)
- **📊 Pandas + NumPy**: Data processing and analysis

### Frontend Technologies
- **🎨 Bootstrap 5**: Modern responsive framework
- **⚡ Jinja2**: Server-side templating
- **📱 FontAwesome**: Professional icons
- **🎯 JavaScript ES6+**: Interactive functionality

### Infrastructure
- **⚡ Flask-SocketIO**: WebSocket support for real-time agent monitoring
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
python -m venv flasking
source flasking/bin/activate  # On Windows: flasking\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### 2️⃣ Database Initialization
```bash
# Automatic setup (recommended)
python setup_database.py

# This will:
# ✅ Create MySQL database 'electricity_load_db'
# ✅ Initialize user, weather, and electricity load tables
# ✅ Load 274+ historical weather records
# ✅ Test all connections
```

### 3️⃣ Configuration (Optional)
Create `.env` file in the **project root** (not `backend/.env`) for enhanced features:
```env
# Database (auto-configured for XAMPP)
DB_HOST=localhost
DB_PORT=3306
DB_NAME=electricity_load_db
DB_USER=root
DB_PASSWORD=

# Gemini AI (cloud LLM — used when LM Studio is offline)
GEMINI_API_KEY=your_google_api_key_here

# Groq Cloud (free fallback when both LM Studio and Gemini are unavailable)
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# Local LLM — default port for LM Studio
LM_STUDIO_API_URL=http://127.0.0.1:1234

# LangGraph Orchestration (enabled — all electricity forecasts use the 7-node graph)
USE_LANGGRAPH_ORCHESTRATION=true

# LangSmith Tracing (optional — traces every LangGraph node)
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=electricity-load-forecasting
```

> **Important**: All API keys must be in the **root `.env`** file. The app loads `load_dotenv()` from the project root — keys in `backend/.env` are not auto-loaded.

### 4️⃣ Launch Application
```bash
# Start Flask server
python app.py

# Server will be available at:
# 🌐 http://localhost:5000
# 🔑 Auth: http://localhost:5000/auth/login
# 🌤️ Weather: http://localhost:5000/auth/weather
```

### Render Config Note (Deferred Local-Dev Debt)
- Local development is the primary workflow and uses XAMPP MySQL + root `.env`.
- `render.yaml` is retained as a legacy/optional cloud helper and may show editor schema warnings depending on VS Code YAML schemas.
- These warnings are currently non-blocking for local development and are tracked as deferred cleanup work rather than an immediate implementation blocker.

### 5️⃣ Access Weather Dashboard
1. **Register/Login** at `http://localhost:5000/auth/signup`
2. **Navigate to Weather Dashboard** (automatically available after login)
3. **Select Prediction Method**:
   - **LangGraph Multi-Agent**: Ultimate AI with specialized agents
   - **Local LLM Only**: Privacy-focused predictions
   - **Statistical Analysis**: Mathematical baseline

## 🌤️ Weather Prediction Methods

### 🕸️ LangGraph Multi-Agent Pipeline (Recommended)
- **5 Specialised Agents**: Data Collector → Pattern Analyzer → Meteorologist → Confidence Assessor → Prediction Generator
- **Qwen3-14B CoT**: Structured JSON output with exactly N day objects, rendered as emoji day cards
- **Scaled Resources**: Token budget and HTTP timeout scale with day count (3d=600 tok/90s → 14d=1300 tok/225s)
- **KV Cache Clearing**: Frees LM Studio cache before 7+ day requests, preventing mid-generation stalls
- **WebSocket Monitoring**: Real-time agent progress streamed to the dashboard
- **Robust Fallbacks**: Qwen3 CoT → Gemini → Groq Cloud → Statistical JSON (always returns structured cards)

**Best for**: All forecast lengths (3–14 days), maximum AI quality

### 🏠 Local LLM via LM Studio
- **Complete Privacy**: All processing happens locally, no data leaves the machine
- **No API Limits**: Unlimited predictions without quotas
- **Qwen3 Optimised**: `/no_think` suppression, `strip_thinking()` post-processing
- **Circuit Breaker**: Open circuit returns immediately on repeated failures

**Best for**: Privacy-conscious users

### ☁️ Groq Cloud (Automatic Gemini Fallback)
- **Auto-Activates**: When Gemini API key expires or quota is exceeded, Groq Cloud is used automatically
- **Llama-3.3-70B**: High-quality open-source model via Groq's fast inference API
- **Same Output Format**: Returns prediction text processed by the same structured day-card pipeline
- **Free Tier**: No cost for moderate usage

**Best for**: Seamless continuity when Gemini is down — users see no difference

### 📊 Statistical Analysis (Always-Available Fallback)
- **JSON Day Objects**: Returns same structured format as AI methods — renders day cards
- **Current-Conditions Seeded**: Uses live temperature/humidity/wind as baseline
- **Seasonal Variation**: Applies daily variation patterns
- **Zero Dependencies**: No LM Studio, no API keys required

**Best for**: Reliable baseline when all AI services are unavailable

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
- **Circuit Breakers** (`backend/circuit_breaker.py`): 3 named breakers — `lm_studio`, `langgraph`, `ensemble`. Trips after repeated failures, returns immediately while open, self-resets after cooldown
- **Multi-Layer Fallbacks**: Every prediction path degrades gracefully through LM Studio → Gemini → Groq Cloud → Statistical — AI failure never surfaces as a 500 error to the user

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
| GET | `/auth/weather` | Weather prediction interface |

### Weather Prediction API (legacy-compatible)

These endpoints are kept for backward compatibility and mirror the newer `/api/forecast/*` routes. New clients should prefer the forecast endpoints documented below.

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/weather/predict` | Standard AI prediction |
| POST | `/api/weather/predict-local` | Local LLM prediction |
| POST | `/api/weather/predict-hybrid` | Hybrid smart fallback |
| POST | `/api/weather/predict-langgraph` | **🆕 LangGraph 5-agent pipeline (3–14 day cards)** |
| POST | `/api/weather/predict-ensemble` | **🆕 Ensemble of all methods** |

### Forecast / Electricity Load API
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/forecast/electricity` | Electricity load forecast from weather + calendar features (uses LangGraph orchestration by default) |
| POST | `/api/forecast/electricity-orchestrated` | **🆕 LangGraph-orchestrated electricity forecast** — always uses the 7-node orchestration graph with tracing |
| POST | `/api/forecast/predict-langgraph` | LangGraph multi-agent forecast (load-focused alias) |
| POST | `/api/forecast/predict-ensemble` | Ensemble forecast alias (bridged from weather endpoints) |
| POST | `/api/forecast/actual-load` | Deterministic forecast feedback ingestion (`forecast_id` or composite key) |
| GET | `/api/forecast/health` | Forecast quality metrics, alert flags, and historical snapshots |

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

Admin monitoring:
- `GET /api/monitoring/service-principal-audit`
- Query params: `service_name`, `status_code`, `limit`
- Response includes principal-level outcomes (`ingestion_success`, replay/rate/validation failures)

### Data & Analysis API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/weather/data-summary` | Weather data overview |
| GET | `/api/weather/recent-data` | Recent weather observations |
| GET | `/api/monitoring/dashboard` | **Live p50/p95/p99 latency + success metrics** |

### Service Status API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/weather/lm-studio-status` | LM Studio availability |
| GET | `/api/weather/langgraph-status` | LangGraph pipeline status |
| GET | `/api/forecast/electricity/status` | Electricity model status |
| GET | `/api/monitoring/circuit-breakers` | Circuit breaker states |
| GET | `/health` | Application health check |

### LM Studio Setup
```bash
# 1. Download LM Studio from https://lmstudio.ai/
# 2. Download recommended model:
#    - qwen/qwen3-14b (14GB, optimised — best results)
#    - qwen2.5-14b-instruct (14GB, fast alternative)
#    - mistral-7b-instruct (7GB, lightweight)
# 3. Start Local Server in LM Studio
# 4. Verify endpoint: http://127.0.0.1:1234
# 5. App auto-detects the model and applies Qwen3 optimisations
#    (strips <think> tags, injects /no_think, clears KV cache for 7+ day forecasts)
```

### Google AI Integration
```bash
# 1. Get API key from Google AI Studio
# 2. Add to root .env file: GEMINI_API_KEY=your_key
# 3. Restart application
# 4. Enhanced predictions with Gemini will be available
# 5. If Gemini quota expires, Groq Cloud takes over automatically
```

## 🚨 Troubleshooting Guide

### MySQL Connection Issues
```bash
# Check XAMPP MySQL status
# ❌ XAMPP not running: Start MySQL service in XAMPP Control Panel
# ❌ Port 3306 busy: Check if another MySQL service is running
# ❌ Access denied: Verify credentials in .env file
# ❌ Database doesn't exist: Run python setup_database.py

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

### LM Studio Issues
```bash
# ❌ LM Studio not detected
# 1. Ensure LM Studio is running
# 2. Start Local Server in LM Studio
# 3. Check endpoint: http://127.0.0.1:1234/v1/models
# 4. Load Qwen3-14B (or compatible model)

# Test LM Studio connectivity
curl http://127.0.0.1:1234/v1/models
# Should return JSON with available models

# ❌ 7/10/14-day forecast times out or returns wrong day count
# App automatically clears LM Studio KV cache (POST /slots/{id}/action)
# before large requests — requires LM Studio >= 0.3.5
# If on older version, reduce forecast days or restart LM Studio manually

# ❌ <think> tags leaking into output
# App injects /no_think in every system prompt and sets
# chat_template_kwargs: {enable_thinking: false} in the payload
# If still appearing: ensure Qwen3 model is loaded (not Qwen2.5)
```

### AI Service Issues
```bash
# ❌ "Service not available" errors
# 1. Check GEMINI_API_KEY and GROQ_API_KEY in root .env file
#    (NOT backend/.env — only root .env is auto-loaded)
# 2. Verify internet connection for cloud AI (Gemini / Groq)
# 3. Ensure LM Studio is running for local AI
# 4. Fallback chain: LM Studio → Gemini → Groq Cloud → Statistical
#    At least statistical always works — you should never see a 500
```

### Common Fixes
```bash
# Reset everything (nuclear option)
# 1. Stop Flask application
# 2. Drop electricity_load_db database in phpMyAdmin
# 3. Run: python setup_database.py
# 4. Run: python app.py

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall --no-cache-dir

# Check logs for detailed error information
# Logs are printed to console with detailed service status
```

## 🎯 Development & Testing

### Running Tests
```bash
# Full evaluation pipeline (64 tests)
python test_eval_pipeline.py      # auth, rate limiter, circuit breaker,
                                  # prompt security, validators, observability

# Electricity model, pipeline, orchestration & observability tests (178 tests)
python -m pytest test_forecast_pipeline.py \
                 test_forecast_orchestration_graph.py \
                 test_forecast_orchestration_routes.py \
                 test_prediction_horizons.py \
                 test_jma_weather_features.py \
                 test_forecast_health_endpoints.py \
                 test_electricity_fallback_contract.py \
                 test_electricity_service_routing.py \
                 test_drift_alerter.py \
                 test_tepco_actual_load.py \
                 test_electricity_model.py \
                 test_frontend_smoke.py -v

# Manual API testing (all day counts — requires login cookie)
curl -X POST http://localhost:5000/api/forecast/predict-langgraph \
  -H "Content-Type: application/json" \
  -d '{"location": "Tokyo", "timeframe": 7}' \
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
# 1. Add routes in the relevant backend/routes_*.py module
#    (routes_forecast.py, routes_weather.py, routes_electricity.py, etc.)
# 2. Register new route modules in backend/routes.py if adding a new domain
# 3. Add services in backend/weather_service.py or a new service file
# 4. Update models in backend/models.py if needed

# Frontend development
# 1. Update templates in frontend/templates/
# 2. Add styling in frontend/static/css/
# 3. Add JavaScript in frontend/static/js/
```

## 🔮 Future Roadmap

### ✅ Completed (Feb–Apr 2026)
- **✅ LangGraph 5-Agent Pipeline**: Full multi-agent weather prediction
- **✅ Extended Forecasts**: 3–14 day structured day cards, all Qwen3-powered
- **✅ Ensemble Methods**: Ensemble service combining multiple AI approaches
- **✅ Rate Limiting + Prompt Security**: Token bucket + 18-pattern injection protection
- **✅ Circuit Breakers**: Fault isolation for all AI services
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
- **✅ Forecast Orchestration Graph**: LangGraph `StateGraph` wrapping all `ForecastPipeline` stages as 7 orchestration nodes with conditional routing (full vs. degraded path), JMA retry edges, per-node WebSocket broadcasting, ML observability trace integration, and LangSmith-compatible tracing via `LANGCHAIN_TRACING_V2`. Enabled by default for all electricity forecasts
- **✅ LangGraph-Only Electricity Forecasting**: All electricity forecasts run through the LangGraph 7-node orchestration graph by default, with per-node pipeline trace visualization showing timing bars, success/fail status, route decision, and JMA source badges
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
    N -->|Better or equal| O["Save electricity_model_rf.pkl"]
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
- **LangChain**: For powerful LLM orchestration framework
- **LM Studio**: For local LLM hosting capabilities
- **Google AI**: For Gemini API integration
- **Flask Community**: For excellent web framework
- **Bootstrap**: For responsive UI components

---

**Made with ❤️ using Flask, LangChain, and AI technologies**

*Experience the future of weather prediction with multiple AI approaches, local privacy, and intelligent fallbacks.*

