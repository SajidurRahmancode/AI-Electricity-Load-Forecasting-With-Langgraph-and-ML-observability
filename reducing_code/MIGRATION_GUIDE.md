# POC Cleanup — Migration Guide

## Files to REPLACE (copy from outputs/)
These files have been rewritten. Replace originals with the versions in outputs/:

| Output File | Replaces |
|---|---|
| app.py | app.py |
| backend/controllers/__init__.py | backend/controllers/__init__.py |
| backend/controllers/auth_controller.py | backend/controllers/auth_controller.py |
| backend/controllers/electricity_controller.py | backend/controllers/electricity_controller.py |
| backend/controllers/user_controller.py | backend/controllers/user_controller.py |
| backend/helpers/electricity_helpers.py | backend/helpers/electricity_helpers.py |
| backend/views/forms.py | backend/views/forms.py |
| frontend/templates/dashboard.html | frontend/templates/dashboard.html |
| frontend/templates/forecast_dashboard.html | frontend/templates/forecast_dashboard.html |
| frontend/static/js/forecast.js | frontend/static/js/forecast.js |

## Files to DELETE entirely

```
wsgi.py                                          # gunicorn entry point, not needed for POC
backend/controllers/auth_api_controller.py       # JWT auth API
backend/services/primary_electricity_service.py  # PrimaryElectricityModelService subclass
backend/infrastructure/rate_limiter.py           # token bucket rate limiter
backend/infrastructure/prompt_security.py        # prompt injection guard
backend/infrastructure/validators.py             # pydantic validators (used by prompt_security)
frontend/templates/profile.html                  # profile edit page
data/jma_raw/                                    # cached scrape JSON files (auto-regenerated)
```

## What Was Removed and Why

| Removed | Reason |
|---|---|
| JWT auth (`auth_api_controller.py`) | POC uses session auth only |
| Canary model system | A/B testing infra, not part of POC story |
| User CRUD API (`GET/PUT/DELETE /api/users`) | Not needed for POC demo |
| Admin dashboard UI (modals) | POC doesn't need user management UI |
| `PrimaryElectricityModelService` subclass | Path-search logic moved inline to `electricity_helpers.py` |
| `wsgi.py` + gunicorn setup | Running `python app.py` for POC |
| Horizon comparison (Compare 24h/48h/72h) | Nice feature but not core to POC |
| Profile/delete account pages | Not relevant to POC story |
| Rate limiter | Production concern |
| Prompt security guard | Production hardening |

## What Was Kept (Core POC)

- LangGraph 7-node orchestration graph
- ML electricity forecast pipeline (GradientBoosting)
- ML observability (JSONL tracing, rolling metrics)
- JMA weather scraping and feature resolution
- Session-based auth (login/signup/logout)
- Forecast dashboard with pipeline trace visualization
- Hourly load Chart.js chart

## Quick Verification After Applying

1. `python app.py` starts without import errors
2. Login at http://localhost:5000/auth/login
3. Navigate to Forecast Dashboard
4. Run a forecast — should see LangGraph pipeline trace with node timing bars
