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
