from flask import Blueprint
import logging
from backend.helpers.utils import get_production_guards
from backend.helpers.auth_helpers import coerce_user_id as _coerce_user_id
from backend.controllers.user_controller import register_auth_user_routes
from backend.controllers.electricity_controller import register_electricity_routes
from backend.controllers.monitoring_controller import register_monitoring_routes
from backend.controllers.forecast_controller import register_forecast_routes
from backend.controllers.scraper_controller import register_scraper_routes
from backend.services.replay_guard_service import (
    validate_service_replay_guard,
    record_service_principal_audit,
    _SERVICE_REPLAY_CACHE,
    _SERVICE_AUDIT_FALLBACK,
)

try:
    from backend.services.websocket_service import websocket_service
except Exception:
    websocket_service = None

_guards = get_production_guards()
PRODUCTION_GUARDS = _guards['active']
rate_limiter = _guards['rate_limiter']
circuit_breakers = _guards['circuit_breakers']
security_guard = _guards['security_guard']
observability = _guards['observability']
ValidationError = _guards['ValidationError']
PYDANTIC_AVAILABLE = _guards['pydantic_available']

logger = logging.getLogger(__name__)

api = Blueprint('api', __name__)

register_auth_user_routes(api)

from backend.helpers.electricity_helpers import (
    get_primary_electricity_model as _get_primary_electricity_model,
    get_canary_electricity_model as _get_canary_electricity_model,
    get_trained_electricity_model as _get_trained_electricity_model,
    persist_forecast_ledger_entry as _persist_forecast_ledger_entry,
    record_electricity_prediction_observability as _record_electricity_prediction_observability_impl,
)


def _record_electricity_prediction_observability(result, request_data, default_method):
    _record_electricity_prediction_observability_impl(
        result, request_data, default_method,
        production_guards=PRODUCTION_GUARDS,
        observability=observability,
    )


register_forecast_routes(
    api,
    validate_service_replay_guard=lambda actor, payload: validate_service_replay_guard(actor, payload),
    record_service_principal_audit=lambda **kwargs: record_service_principal_audit(**kwargs),
)

register_electricity_routes(
    api,
    get_primary_electricity_model=lambda: _get_primary_electricity_model(),
    get_canary_electricity_model=lambda: _get_canary_electricity_model(),
    get_trained_electricity_model=lambda: _get_trained_electricity_model(),
    persist_forecast_ledger_entry=lambda **kwargs: _persist_forecast_ledger_entry(**kwargs),
    record_electricity_prediction_observability=lambda **kwargs: _record_electricity_prediction_observability(**kwargs),
    get_websocket_service=lambda: websocket_service,
)

register_scraper_routes(api)
register_monitoring_routes(api)
