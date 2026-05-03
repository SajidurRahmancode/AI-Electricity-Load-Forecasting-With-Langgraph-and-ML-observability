"""API blueprint assembly — registers sub-controllers for POC.

Removed: JWT auth API, rate limiter, prompt security, canary model.
Kept: electricity forecast routes, scraper routes, health check.
"""

from flask import Blueprint
import logging
from backend.controllers.user_controller import register_auth_user_routes
from backend.controllers.electricity_controller import register_electricity_routes
from backend.controllers.scraper_controller import register_scraper_routes

logger = logging.getLogger(__name__)

api = Blueprint('api', __name__)

# Auth/session + basic user health
register_auth_user_routes(api)

# Electricity forecast routes
from backend.helpers.electricity_helpers import (
    get_primary_electricity_model as _get_primary_electricity_model,
    persist_forecast_ledger_entry as _persist_forecast_ledger_entry,
)

register_electricity_routes(
    api,
    get_primary_electricity_model=_get_primary_electricity_model,
    persist_forecast_ledger_entry=_persist_forecast_ledger_entry,
)

# JMA weather scraper endpoints
register_scraper_routes(api)
