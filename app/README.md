# Application Domain

This directory contains the FastAPI web application for serving electricity load forecasts.

## Structure

- **backend/** - FastAPI backend (controllers, services, models)
- **frontend/** - Frontend UI (Jinja2 + Bootstrap)
- **api_runners/** - API server startup scripts
- **workers/** - Background workers for scheduled tasks

## Usage

Start the application with:
```bash
python app/api_runners/run_api.py
```

## 🕸️ Codebase Architecture (Graphify Insights)

Based on our Graphify Knowledge Graph report:
- **`MLObservabilityService`** (in `backend/infrastructure/`) is a "God Node", connecting to many parts of the application for telemetry logging.
- **`ElectricityModelService`** (in `backend/services/`) and **`ForecastPipeline`** are the primary execution hubs within the app domain, routing data between controllers and the ML domain.
- The authentication and controller layers form distinct isolated communities, communicating predominantly through standard MVC patterns.
