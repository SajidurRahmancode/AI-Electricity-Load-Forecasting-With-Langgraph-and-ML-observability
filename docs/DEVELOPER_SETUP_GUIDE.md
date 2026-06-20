# Developer Setup Guide

**Welcome to the AI Electricity Load Forecasting Project!**

This guide will help you get up and running quickly with our monorepo structure.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Prerequisites](#prerequisites)
3. [Initial Setup](#initial-setup)
4. [Project Structure](#project-structure)
5. [Running the Application](#running-the-application)
6. [Development Workflow](#development-workflow)
7. [Testing](#testing)
8. [Databricks Pipeline](#databricks-pipeline)
9. [Troubleshooting](#troubleshooting)

---

## 🎯 Project Overview

Production-grade electricity load forecasting system with:
- **FastAPI backend** with LangGraph orchestration
- **ML pipeline** for training and serving models
- **Real-time MLOps** observability with MLflow
- **Databricks integration** for scalable ML workflows
- **Background workers** for data scraping

**Technology Stack:** Python 3.12+, FastAPI, scikit-learn, MLflow, LangGraph, Databricks

---

## ✅ Prerequisites

### Required
- Python 3.12+
- pip & Git
- Virtual environment tool

### Optional
- Docker
- PostgreSQL
- Databricks workspace

---

## 🚀 Initial Setup

### 1. Clone & Setup Virtual Environment

```bash
git clone <repo-url>
cd AI-Electricity-Load-Forecasting-With-Langgraph-and-ML-observability

# Create venv
python -m venv .venv

# Activate (Windows)
.venv\Scripts\Activate.ps1

# Activate (Linux/macOS)
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp shared/config/.env.example .env
# Edit .env with your settings
```

### 4. Initialize Database

```bash
alembic -c shared/config/alembic.ini upgrade head
```

### 5. Verify Setup

```bash
python -c "from app.backend.models import get_db; print('✅ Backend OK')"
python -c "from ml.feature_engineering.feature_engineering import build_features; print('✅ ML OK')"
```

---

## 🏗️ Project Structure (Monorepo - June 2026)

```
ml/                     # Machine Learning Domain
├── databricks/notebooks/   (6 notebooks)
├── training/
├── feature_engineering/
├── models/
├── data/
├── monitoring/
└── utils/

app/                    # Application Domain
├── backend/
│   ├── controllers/
│   ├── services/
│   ├── infrastructure/
│   └── models/
├── frontend/
├── api_runners/
└── workers/

shared/                 # Shared Resources
├── config/
├── data/
└── migrations/

tests/                  # Organized Tests
├── unit/ml/
├── unit/backend/
├── integration/
└── e2e/

docs/                   # Documentation
```

**Key Import Changes (June 2026 Migration):**
- ❌ OLD: `from backend.ml.*`
- ✅ NEW: `from ml.*`
- ❌ OLD: `from backend.*`
- ✅ NEW: `from app.backend.*`

See `IMPORT_MAPPING.txt` for complete reference.

---

## ▶️ Running the Application

### Start Everything

```bash
python app/api_runners/app.py
```

### Or Run Separately

```bash
# Terminal 1: API
python app/api_runners/run_api.py

# Terminal 2: Worker
python app/workers/run_worker.py
```

### Access Application

- Login: http://localhost:5000/auth/login
- Dashboard: http://localhost:5000/auth/dashboard
- Forecasts: http://localhost:5000/auth/forecasts
- MLOps: http://localhost:5000/auth/observability
- Health: http://localhost:5000/health

**Default credentials:** admin / admin123

---

## 🔄 Development Workflow

### Common Tasks

```bash
# Train model
python ml/training/train_electricity_model.py

# Build training data
python ml/training/build_real_training_data.py

# Import TEPCO data
python app/backend/scripts/build_tepco_dataset.py

# Run backtest
python ml/training/backtest_walkforward.py
```

### Import Conventions

```python
# Correct imports (post-migration)
from ml.feature_engineering.feature_engineering import build_features
from app.backend.services.electricity_model_service import ElectricityModelService
from shared.data import data_path
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Specific categories
pytest tests/unit/ml/ -v
pytest tests/unit/backend/ -v
pytest tests/integration/ -v

# With coverage
pytest tests/ --cov=app --cov=ml --cov-report=html
```

**Test Organization:**
- `tests/unit/ml/` - ML module tests
- `tests/unit/backend/` - Backend tests
- `tests/integration/` - Integration tests
- `tests/e2e/` - End-to-end tests

---

## 📊 Databricks Pipeline

6 notebooks in `ml/databricks/notebooks/`:
1. TEPCO Data Ingestion
2. JMA Weather Scraping
3. Feature Engineering
4. Model Training
5. Model Serving Setup

See `docs/DATABRICKS_PIPELINE_SETUP.md` for details.

---

## 🔧 Troubleshooting

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'backend'`

**Solution:** Update to new import paths:
```python
# OLD: from backend.ml.feature_engineering import ...
# NEW: from ml.feature_engineering.feature_engineering import ...
```

### Database Errors

**Problem:** `no such table`

**Solution:**
```bash
alembic -c shared/config/alembic.ini upgrade head
```

### Missing Dependencies

**Problem:** `ModuleNotFoundError`

**Solution:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 📚 Resources

- **Main README**: `README.md`
- **Testing Guide**: `docs/TESTING_GUIDE.md`
- **Migration Report**: `MIGRATION_COMPLETE.md`
- **Import Mapping**: `IMPORT_MAPPING.txt`

**External:**
- TEPCO Data: https://www4.tepco.co.jp/en/forecast/html/download_year-e.html
- JMA Weather: https://www.data.jma.go.jp/risk/obsdl/index.php
- FastAPI: https://fastapi.tiangolo.com/
- MLflow: https://mlflow.org/docs/latest/

---

## 🎉 You're Ready!

✅ Environment set up
✅ Project structure understood
✅ Application running
✅ Tests ready

**Next Steps:**
1. Explore the codebase
2. Run the test suite
3. Check out Databricks pipeline
4. Make your first contribution

**Welcome to the team! 🚀**

---

*Last updated: June 20, 2026*
*Monorepo structure - Post-migration*
