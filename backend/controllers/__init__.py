"""API blueprint assembly — registers all route sub-controllers."""

import logging

from flask import Blueprint

from backend.controllers.user_controller import register_auth_user_routes
from backend.controllers.electricity_controller import register_electricity_routes
from backend.helpers.electricity_helpers import (
    get_primary_electricity_model as _get_primary_electricity_model,
    persist_forecast_ledger_entry as _persist_forecast_ledger_entry,
)

logger = logging.getLogger(__name__)

api = Blueprint('api', __name__)

register_auth_user_routes(api)

register_electricity_routes(
    api,
    get_primary_electricity_model=_get_primary_electricity_model,
    persist_forecast_ledger_entry=_persist_forecast_ledger_entry,
)