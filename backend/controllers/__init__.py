"""API blueprint assembly — loads production guards and registers sub-controllers.

Initialises the shared ``api`` Flask blueprint (url_prefix ``/api``) and wires
up all sub-controller route registrations.  Production middleware guards
(rate-limiter, prompt-security, ML observability) are resolved once at import
time via ``get_production_guards()`` so every sub-controller shares the same
singleton instances.
"""

from flask import Blueprint
import logging
from backend.helpers.utils import get_production_guards
from backend.helpers.auth_helpers import coerce_user_id as _coerce_user_id
from backend.controllers.user_controller import register_auth_user_routes
from backend.controllers.electricity_controller import register_electricity_routes
from backend.controllers.scraper_controller import register_scraper_routes

# --- Production middleware singletons ----------------------------------------
# Resolved once at import time; each guard degrades gracefully to a no-op when
# its underlying dependency (pydantic, observability backend, etc.) is absent.
_guards = get_production_guards()
PRODUCTION_GUARDS = _guards['active']         # list of active guard names
rate_limiter = _guards['rate_limiter']         # token-bucket rate limiter
security_guard = _guards['security_guard']     # prompt-injection regex scanner
observability = _guards['observability']       # ML observability logger
ValidationError = _guards['ValidationError']   # pydantic ValidationError (or None)
PYDANTIC_AVAILABLE = _guards['pydantic_available']

logger = logging.getLogger(__name__)

# Shared API blueprint — all sub-controllers register their routes onto this.
api = Blueprint('api', __name__)

# --- Sub-controller route registration ---------------------------------------
# 1. Auth/session + user CRUD (JWT-protected)
register_auth_user_routes(api)

# 2. Electricity forecast routes — dependencies are injected as callables so
#    the controller module stays decoupled from the concrete model-loading and
#    ledger-persistence implementations in helpers/electricity_helpers.
from backend.helpers.electricity_helpers import (
    get_primary_electricity_model as _get_primary_electricity_model,
    get_canary_electricity_model as _get_canary_electricity_model,
    get_trained_electricity_model as _get_trained_electricity_model,
    persist_forecast_ledger_entry as _persist_forecast_ledger_entry,
)


register_electricity_routes(
    api,
    get_primary_electricity_model=lambda: _get_primary_electricity_model(),
    get_canary_electricity_model=lambda: _get_canary_electricity_model(),
    get_trained_electricity_model=lambda: _get_trained_electricity_model(),
    persist_forecast_ledger_entry=lambda *args, **kwargs: _persist_forecast_ledger_entry(*args, **kwargs),
)

# 3. JMA weather scraper endpoints
register_scraper_routes(api)
