# 🚀 How to Run Your Flask Application with LangGraph

## Quick Start (Recommended)

### Option 1: Using PowerShell Script
```powershell
# Run the automated startup script
.\start_backend.ps1
```

The script automatically uses a short drive mapping (for example `Z:\`) on long
Windows paths to avoid scikit-learn import failures.

### Option 2: Manual Startup
```powershell
# 1. (Recommended on Windows) map a short drive to this project
subst Z: "O:\portfolio\Github upload\AI-Powered Electricity Load Forecasting with Web Scraping, LangGraph Multi-Agent System, RAG, and ML Observability"

# 2. Install/update dependencies (if needed)
Z:\.venv\Scripts\python.exe -m pip install -r Z:\requirements.txt

# 3. Run the application
Z:\.venv\Scripts\python.exe Z:\app.py
```

## 🌐 Application URLs

Once running, your application will be available at:

- **Main Application**: http://localhost:5000
- **Login Page**: http://localhost:5000/auth/login  
- **Signup Page**: http://localhost:5000/auth/signup
- **Dashboard**: http://localhost:5000/auth/dashboard (after login)

## 🤖 LangGraph API Endpoints

### Forecasting with Multi-Agent AI
```
POST http://localhost:5000/api/forecast/predict-langgraph
Content-Type: application/json

{
    "location": "Tokyo, Japan",
    "timeframe": 3
}
```

Note: `Tokyo, Japan` is an example input. The forecast endpoint accepts other locations.

### Check Electricity Model Status
```
GET http://localhost:5000/api/electricity/model-status
```

## 📋 Prerequisites

### 1. Database & Dataset Setup
- **XAMPP**: Install and start XAMPP, then start the **MySQL** service.
- **Python Setup**:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **Automated Data Initialization**:
  ```powershell
  # Tables are auto-created on first app start via init_database.py
  python app.py
  ```
  The app uses datasets in `data/` including:
  - `real_training_data.csv` (Primary load model — 35K rows of real TEPCO demand + Open-Meteo weather)
  - `Generated_electricity_load_japan_past365days_reduced.csv` (Synthetic fallback for testing)

### 2. Environment Variables (Optional)
Create a `.env` file in the **project root** (or copy `.env.example` to `.env` and adjust values):
```env
# Database Configuration
DB_HOST=localhost
DB_PORT=3306
DB_NAME=electricity_load_db
DB_USER=root
DB_PASSWORD=

# Security Keys
FLASK_SECRET_KEY=your-secret-key-here
JWT_SECRET_KEY=jwt-secret-string
CSRF_SECRET_KEY=csrf-secret-change

# LangGraph Orchestration (enabled — electricity forecasts use the 7-node graph)
USE_LANGGRAPH_ORCHESTRATION=true
```

> **Important**: All keys must be in the **root `.env`** file. `backend/.env` is not auto-loaded.


### 3. Python Dependencies
All dependencies are listed in `requirements.txt` including:
- Flask and related packages
- Database connectors (PyMySQL)
- AI/ML packages (LangGraph)
- Security packages (JWT, bcrypt)

## 🔧 Troubleshooting

### Virtual Environment Issues
```powershell
# If activation fails, recreate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### scikit-learn Import Errors on Windows Long Paths
- Symptom: `ModuleNotFoundError` for internal sklearn modules (for example `_middle_term_computer`) even though files exist.
- Cause: Windows path-length limits on very long project directories.
- Fix: run Python from a short mapped drive path (for example `Z:\.venv\Scripts\python.exe`) or enable Windows long paths system-wide.

### Database Connection Issues
- Ensure XAMPP MySQL is running
- Check database name exists: `electricity_load_db`
- Verify credentials in .env file

### LangGraph Import Issues
- Dependencies automatically handle graceful fallbacks
- LangGraph features will be disabled if imports fail
- Core weather prediction still works

### Port Already in Use
```powershell
# Change port in app.py or kill existing processes
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

## 🎯 Testing the Application

### 1. Basic Functionality Test
1. Navigate to http://localhost:5000
2. Create a new user account
3. Login to access dashboard

### 2. Electricity Forecast Test
```javascript
// Test in browser console or Postman
fetch('http://localhost:5000/api/electricity/model-status')
  .then(r => r.json())
  .then(data => console.log('Model Status:', data));

// Test electricity forecast
fetch('http://localhost:5000/api/forecast/electricity', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    location: 'Tokyo',
    days: 3
  })
}).then(r => r.json()).then(console.log);
```

## 📊 System Architecture

Database initialization uses `init_database.py` (runtime schema fallback) which creates tables automatically on first app start.

```
┌─────────────────┐    ┌──────────────────┐
│   Flask App     │────│   Database       │
│   (Port 5000)   │    │   (MySQL/XAMPP)  │
└─────────────────┘    └──────────────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────────┐
│ LangGraph       │────│ 5 AI Agents     │
│ Multi-Agent     │    │ Weather System   │
│ System          │    └──────────────────┘
└─────────────────┘
```

## 🌟 Features Available

### Standard Features
- ✅ User authentication (login/signup) with `@require_auth` decorator
- ✅ Session management
- ✅ CSRF protection
- ✅ Database integration
- ✅ RESTful API endpoints
- ✅ **Token Bucket Rate Limiter** (60 req/hr authenticated, 10 req/hr anonymous)
- ✅ **Prompt Injection Protection** (18 block patterns)
- ✅ **ML Observability** (p50/p95/p99 latency + JSONL tracing)

### Advanced AI Features  
- ✅ **LangGraph Orchestration Graph** — LangGraph `StateGraph` wrapping all 7 `ForecastPipeline` stages as nodes (conditional routing, JMA retry, ML observability tracing). All electricity forecasts use orchestration by default
- ✅ **Artifact Pinning** — Automated retrains blocked from overwriting promoted artifacts with worse models (`--force-overwrite` to bypass)
- ✅ **ETL-Before-Retrain** — Drift-triggered retrains refresh `real_training_data.csv` from the latest scraped DB data before training (graceful fallback if insufficient rows)
- ✅ **Degraded-Mode Fallbacks** — Heuristic/statistical baselines when model artifacts or weather inputs are unavailable
- ✅ **Ensemble Prediction Service**

## 🚀 Ready to Launch!

Your Flask application with LangGraph multi-agent weather prediction is ready to run. Use the PowerShell script for the easiest startup experience:

```powershell
.\start_backend.ps1
```

Then visit http://localhost:5000 to begin! 🌤️🤖