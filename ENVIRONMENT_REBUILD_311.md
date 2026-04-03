# Python 3.11 Environment Rebuild Guide

**Goal:** Recreate the `flasking_py311` virtual environment with a stable numeric/ML stack so sklearn-based electricity models and numpy-dependent code work reliably again.

This guide assumes **Python 3.11** is installed on Windows and you are running commands from the project root:

```powershell
cd "o:\portfolio\Github upload\AI-Powered Electricity Load Forecasting with Web Scraping, LangGraph Multi-Agent System, RAG, and ML Observability"
```

---

## 1. When to Use This

Run this procedure if you see any of the following in the `flasking_py311` environment:

- `ModuleNotFoundError: No module named 'sklearn.metrics._pairwise_distances_reduction._middle_term_computer'`
- `module 'numpy' has no attribute '__version__'`
- Import errors when training or loading electricity models in `train_electricity_model.py` or `backend/electricity_model_service.py`

These symptoms indicate that the compiled numeric stack (numpy / scipy / scikit-learn) is corrupted or mismatched.

---

## 2. Known-Good Numeric Stack (Pinned)

The following versions are now **pinned in requirements.txt** and should be used for a fresh Python 3.11 environment:

- `numpy==2.4.2`
- `pandas==3.0.1`
- `scikit-learn==1.8.0`
- `scipy==1.17.1`

These match the working configuration described in `PYTHON311_SUCCESS.md`.

---

## 3. Recreate `flasking_py311` (Windows)

> Recommendation: **rename** the old environment instead of deleting it immediately, so you can recover anything if needed.

```powershell
cd "o:\portfolio\Github upload\AI-Powered Electricity Load Forecasting with Web Scraping, LangGraph Multi-Agent System, RAG, and ML Observability"

# 1) Stop any running app that uses the old env
#    (Ctrl+C in the terminal where app.py is running)

# 2) Rename the old environment (optional but safer)
if (Test-Path .\flasking_py311) {
    Rename-Item .\flasking_py311 flasking_py311_broken
}

# 3) Create a fresh Python 3.11 venv
py -3.11 -m venv flasking_py311

# 4) Activate it
. .\flasking_py311\Scripts\Activate.ps1

# 5) Upgrade pip
python -m pip install --upgrade pip

# 6) Install all project dependencies (uses pinned numeric stack)
python -m pip install -r requirements.txt
```

If you prefer not to rename, you can delete the old folder instead:

```powershell
Remove-Item .\flasking_py311 -Recurse -Force
py -3.11 -m venv flasking_py311
```

---

## 4. Sanity Checks

Run these quick checks inside the **activated** `flasking_py311`:

```powershell
# Check versions
python - << 'EOF'
import numpy, pandas, sklearn, scipy
print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("scipy", scipy.__version__)
EOF

# Check core imports
python - << 'EOF'
import flask, langchain, chromadb
print("✅ Core imports OK")
EOF
```

You should see the pinned versions above for numpy/pandas/sklearn/scipy and no import errors.

---

## 5. Retrain Electricity Models in the New Env

After the new environment is ready, retrain the electricity models so the `.pkl` artifacts match the new scikit-learn build:

```powershell
# GradientBoosting / legacy model
python train_electricity_model.py `
  --model GradientBoosting `
  --out data/electricity_load_model.pkl

# RandomForest / primary RF experiment model
python train_electricity_model.py `
  --model RandomForest `
  --out data/electricity_model_rf.pkl
```

If you have additional experiment scripts under `experiments/`, run the preferred training pipeline there as well.

---

## 6. Start the App with the Fresh Env

```powershell
cd "o:\portfolio\Github upload\AI-Powered Electricity Load Forecasting with Web Scraping, LangGraph Multi-Agent System, RAG, and ML Observability"
. .\flasking_py311\Scripts\Activate.ps1
python app.py
```

On startup you should no longer see numpy/sklearn import errors during ML warmup. The electricity model status endpoint should now show available models:

- `GET http://127.0.0.1:5000/api/weather/electricity-model-status`

---

## 7. Next: End-to-End Testing with curl

Once the environment is rebuilt and the app is running, you can:

1. Log in as the test user `username1@gmail.com` using the JSON login helper.
2. Call electricity prediction, LangGraph, and RAG endpoints.
3. Watch the terminal to confirm login + prediction logging.

See `CURL_TESTS.md` for concrete `curl`/PowerShell examples that:

- Log in via `/api/auth/login-json` with `username1@gmail.com`.
- Hit `/api/health` and `/api/weather/test`.
- Call `/api/forecast/electricity` and `/api/weather/electricity-model-status`.
- Exercise key LangGraph and RAG routes.
