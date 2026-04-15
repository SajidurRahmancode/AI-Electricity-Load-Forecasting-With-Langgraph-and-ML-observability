from flask import Blueprint, request, jsonify, session
from backend.models import (
    db,
    User,
    LoadForecast,
    LoadForecastAudit,
    ServiceReplayNonceGuard,
    ServicePrincipalAuditLog,
)
from backend.extensions import csrf
import json
import hashlib
import logging
import os
from datetime import datetime, timedelta
import threading
import time
from typing import Optional, Any, Dict, List
from backend.logging_config import configure_logging
from backend.route_helpers.auth_helpers import coerce_user_id as _coerce_user_id
from backend.routes_auth_user import register_auth_user_routes
from backend.routes_electricity import register_electricity_routes
from backend.routes_monitoring import register_monitoring_routes
from backend.routes_forecast import register_forecast_routes
from backend.routes_scraper import register_scraper_routes
from backend.routes_weather import register_weather_routes

from backend.auth_guard import (
    require_auth,
    get_session_user_id,
    get_request_actor,
)

try:
    from backend.websocket_service import websocket_service
except Exception:
    websocket_service = None

# ---------------------------------------------------------------------------
# Production AI/ML infrastructure
# ---------------------------------------------------------------------------
try:
    from backend.rate_limiter   import rate_limiter
    from backend.circuit_breaker import circuit_breakers
    from backend.prompt_security import security_guard
    from backend.ml_observability import observability
    try:
        from backend.validators import WeatherPredictionRequest, ValidationError, PYDANTIC_AVAILABLE
    except Exception:
        PYDANTIC_AVAILABLE = False
        WeatherPredictionRequest = None
        ValidationError = Exception
    PRODUCTION_GUARDS = True
except Exception as _prod_err:
    PRODUCTION_GUARDS = False
    logger_boot = logging.getLogger(__name__)
    logger_boot.warning("Production guards not loaded: %s", _prod_err)
    rate_limiter = None
    circuit_breakers = None
    security_guard = None
    observability = None
    WeatherPredictionRequest = None
    ValidationError = Exception
    PYDANTIC_AVAILABLE = False

# Configure logging
configure_logging()
logger = logging.getLogger(__name__)

_SERVICE_REPLAY_LOCK = threading.Lock()
_SERVICE_REPLAY_CACHE: Dict[str, float] = {}
_SERVICE_AUDIT_FALLBACK: List[Dict[str, Any]] = []

api = Blueprint('api', __name__)


register_auth_user_routes(api)

# Initialize weather service and WebSocket integration
# Initialize weather service lazily to prevent boot hangs
_weather_service_instance = None

def get_weather_service():
    """Lazily initialize and return the weather service instance"""
    global _weather_service_instance
    if _weather_service_instance is None:
        try:
            from backend.weather_service import LoadForecastService
            from backend.websocket_service import websocket_service as ws_service
            
            logger.info("🔄 Creating LoadForecastService instance...")
            _weather_service_instance = LoadForecastService()
            
            # Initialize weather service with WebSocket support if LangGraph is available
            if hasattr(_weather_service_instance, 'langgraph_service') and _weather_service_instance.langgraph_service:
                _weather_service_instance.langgraph_service.websocket_service = ws_service
                logger.info("✅ LangGraph service connected to WebSocket")
            
            logger.info("✅ Weather prediction service initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize weather service: {e}")
            return None
    return _weather_service_instance

register_weather_routes(
    api,
    get_weather_service=lambda: get_weather_service(),
    get_websocket_service=lambda: websocket_service,
    persist_forecast_ledger_entry=lambda **kwargs: _persist_forecast_ledger_entry(**kwargs),
)

register_forecast_routes(
    api,
    validate_service_replay_guard=lambda actor, payload: _validate_service_replay_guard(actor, payload),
    record_service_principal_audit=lambda **kwargs: _record_service_principal_audit(**kwargs),
)


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_iso_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        # Support UTC suffix while keeping local naive behavior used by existing code.
        return datetime.fromisoformat(text.replace('Z', '+00:00')).replace(tzinfo=None)
    except ValueError:
        return None


def _parse_service_request_timestamp(raw_value: Any) -> Optional[datetime]:
    """Parse service timestamp from epoch-seconds or ISO-8601 header values."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None

    try:
        # Accept whole-second unix timestamps.
        if text.isdigit():
            return datetime.utcfromtimestamp(int(text))
        as_float = float(text)
        if as_float > 1_000_000_000:
            return datetime.utcfromtimestamp(as_float)
    except (TypeError, ValueError, OverflowError):
        pass

    return _as_iso_datetime(text)


def _service_replay_window_seconds() -> int:
    try:
        value = int(os.getenv('SERVICE_REPLAY_WINDOW_SECONDS', '300'))
    except (TypeError, ValueError):
        value = 300
    return max(30, min(value, 3600))


def _cleanup_service_replay_cache(now_epoch: float) -> None:
    expired = [key for key, expiry in _SERVICE_REPLAY_CACHE.items() if expiry <= now_epoch]
    for key in expired:
        _SERVICE_REPLAY_CACHE.pop(key, None)


def _validate_service_replay_guard(actor: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate timestamp+nonce and enforce dedupe for service ingestion requests."""
    if (actor or {}).get('actor_type') != 'service_account':
        return {'success': True, 'mode': 'not_service'}

    service_name = str(actor.get('service_name') or '').strip() or 'unknown_service'
    nonce = str(request.headers.get('X-Service-Nonce') or '').strip()
    ts_raw = request.headers.get('X-Service-Timestamp')
    request_ts = _parse_service_request_timestamp(ts_raw)

    logger.debug("Replay guard: service=%s nonce=%s ts_raw=%s", service_name, nonce[:16] if nonce else None, ts_raw)

    if not nonce:
        return {
            'success': False,
            'status_code': 400,
            'error': 'Missing X-Service-Nonce header',
            'service_name': service_name,
            'nonce': nonce,
        }
    if len(nonce) < 8 or len(nonce) > 128:
        return {
            'success': False,
            'status_code': 400,
            'error': 'X-Service-Nonce must be between 8 and 128 characters',
            'service_name': service_name,
            'nonce': nonce,
        }
    if request_ts is None:
        return {
            'success': False,
            'status_code': 400,
            'error': 'Missing or invalid X-Service-Timestamp header',
            'service_name': service_name,
            'nonce': nonce,
        }

    now = datetime.utcnow()
    now_epoch = time.time()
    window_seconds = _service_replay_window_seconds()
    drift = abs((now - request_ts).total_seconds())
    if drift > window_seconds:
        logger.warning("Replay guard rejected: service=%s drift=%.1fs window=%ds", service_name, drift, window_seconds)
        return {
            'success': False,
            'status_code': 401,
            'error': f'Service timestamp outside allowed replay window ({window_seconds}s)',
            'service_name': service_name,
            'nonce': nonce,
            'request_timestamp': request_ts,
        }

    request_hash = _hash_payload({
        'service_name': service_name,
        'path': request.path,
        'method': request.method,
        'payload': payload or {},
        'timestamp': request_ts.isoformat(),
    })

    expires_at = now + timedelta(seconds=window_seconds)

    # Primary dedupe store: DB table.
    try:
        existing = ServiceReplayNonceGuard.query.filter_by(
            service_name=service_name,
            nonce=nonce,
        ).first()
        if existing and existing.expires_at and existing.expires_at >= now:
            logger.warning("Replay detected (DB): service=%s nonce=%s", service_name, nonce[:16])
            return {
                'success': False,
                'status_code': 409,
                'error': 'Replay detected: nonce already used in active replay window',
                'service_name': service_name,
                'nonce': nonce,
                'request_timestamp': request_ts,
            }

        # Best-effort cleanup keeps dedupe table bounded.
        ServiceReplayNonceGuard.query.filter(
            ServiceReplayNonceGuard.expires_at < now
        ).delete(synchronize_session=False)

        if existing:
            existing.request_hash = request_hash
            existing.request_timestamp = request_ts
            existing.expires_at = expires_at
        else:
            db.session.add(ServiceReplayNonceGuard(
                service_name=service_name,
                nonce=nonce,
                request_hash=request_hash,
                request_timestamp=request_ts,
                expires_at=expires_at,
            ))
        db.session.commit()

        return {
            'success': True,
            'mode': 'db',
            'service_name': service_name,
            'nonce': nonce,
            'request_timestamp': request_ts,
            'request_hash': request_hash,
        }
    except Exception as exc:
        db.session.rollback()
        logger.debug('Service replay DB guard fallback engaged: %s', exc)

    # Fallback dedupe store: in-memory cache.
    cache_key = f'{service_name}:{nonce}'
    with _SERVICE_REPLAY_LOCK:
        _cleanup_service_replay_cache(now_epoch)
        existing_expiry = _SERVICE_REPLAY_CACHE.get(cache_key)
        if existing_expiry and existing_expiry > now_epoch:
            logger.warning("Replay detected (memory): service=%s nonce=%s", service_name, nonce[:16])
            return {
                'success': False,
                'status_code': 409,
                'error': 'Replay detected: nonce already used in active replay window',
                'service_name': service_name,
                'nonce': nonce,
                'request_timestamp': request_ts,
            }
        _SERVICE_REPLAY_CACHE[cache_key] = now_epoch + window_seconds

    return {
        'success': True,
        'mode': 'memory_fallback',
        'service_name': service_name,
        'nonce': nonce,
        'request_timestamp': request_ts,
        'request_hash': request_hash,
    }


def _record_service_principal_audit(
    actor: Dict[str, Any],
    response_status: int,
    outcome: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    required_scope: str = 'actual-load:ingest',
    nonce: Optional[str] = None,
    request_timestamp: Optional[datetime] = None,
    replay_blocked: bool = False,
    rate_limited: bool = False,
    latency_ms: Optional[float] = None,
) -> None:
    """Write service-principal audit row; fallback to memory if DB unavailable."""
    if (actor or {}).get('actor_type') != 'service_account':
        return

    service_name = str(actor.get('service_name') or 'unknown_service')
    logger.debug("Recording principal audit: service=%s status=%d outcome=%s", service_name, response_status, outcome)
    payload = {
        'service_name': service_name,
        'endpoint': request.path,
        'method': request.method,
        'required_scope': required_scope,
        'nonce': nonce,
        'request_timestamp': request_timestamp.isoformat() if request_timestamp else None,
        'response_status': int(response_status),
        'outcome': str(outcome),
        'replay_blocked': bool(replay_blocked),
        'rate_limited': bool(rate_limited),
        'latency_ms': latency_ms,
        'details_json': json.dumps(details or {}, default=str),
        'ip_address': request.remote_addr,
        'created_at': datetime.utcnow().isoformat(),
    }

    try:
        db.session.add(ServicePrincipalAuditLog(
            service_name=payload['service_name'],
            endpoint=payload['endpoint'],
            method=payload['method'],
            required_scope=payload['required_scope'],
            nonce=payload['nonce'],
            request_timestamp=request_timestamp,
            response_status=payload['response_status'],
            outcome=payload['outcome'],
            replay_blocked=payload['replay_blocked'],
            rate_limited=payload['rate_limited'],
            latency_ms=payload['latency_ms'],
            details_json=payload['details_json'],
            ip_address=payload['ip_address'],
        ))
        db.session.commit()
        return
    except Exception as exc:
        db.session.rollback()
        logger.debug('Service principal audit DB fallback engaged: %s', exc)

    with _SERVICE_REPLAY_LOCK:
        _SERVICE_AUDIT_FALLBACK.append(payload)
        if len(_SERVICE_AUDIT_FALLBACK) > 500:
            del _SERVICE_AUDIT_FALLBACK[:-500]


def _hash_payload(payload: Any) -> str:
    try:
        serialized = json.dumps(payload, sort_keys=True, default=str)
    except Exception:
        serialized = str(payload)
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def _extract_predicted_load_mw(result: Dict[str, Any]) -> Optional[float]:
    if not isinstance(result, dict):
        return None
    for key in ('predicted_load_mw', 'predicted_avg_mw', 'forecast_load_mw'):
        value = _as_float(result.get(key))
        if value is not None:
            return value
    return None


def _infer_horizon_hours(request_data: Dict[str, Any], result: Dict[str, Any]) -> int:
    hours = _as_float((request_data or {}).get('horizon_hours'))
    if hours is None:
        for key in ('days', 'prediction_days', 'timeframe'):
            days = _as_float((request_data or {}).get(key))
            if days is not None:
                hours = days * 24.0
                break
    if hours is None:
        for key in ('days', 'prediction_days', 'timeframe'):
            days = _as_float((result or {}).get(key))
            if days is not None:
                hours = days * 24.0
                break
    if hours is None:
        hours = 24.0
    return int(max(1, min(24 * 14, round(hours))))


def _persist_forecast_ledger_entry(
    result: Dict[str, Any],
    request_data: Dict[str, Any],
    default_location: str,
    default_method: str,
) -> Optional[Dict[str, Any]]:
    """Persist forecast output for auditability and deterministic feedback linking."""
    logger.debug("Persisting forecast ledger: location=%s method=%s", default_location, default_method)
    if not isinstance(result, dict) or not result.get('success'):
        return None

    predicted = _extract_predicted_load_mw(result)
    if predicted is None:
        return None

    location = str(
        result.get('model_region')
        or (request_data or {}).get('region')
        or (request_data or {}).get('location')
        or default_location
        or 'default'
    ).strip() or 'default'

    method = str(result.get('method') or default_method)
    horizon_hours = _infer_horizon_hours(request_data or {}, result)
    actor = get_request_actor()
    actor_id = _as_int(actor.get('actor_id'))
    actor_type = str(actor.get('actor_type') or 'session_user')

    model_info = (result.get('model_info') or {}) if isinstance(result.get('model_info'), dict) else {}
    model_path = str(result.get('model_path') or model_info.get('model_path') or '') or None
    model_version = str(
        result.get('model_version')
        or model_info.get('version')
        or model_info.get('model_type')
        or ''
    ) or None

    features_payload = {
        'forecast_temp': (request_data or {}).get('forecast_temp'),
        'forecast_humidity': (request_data or {}).get('forecast_humidity'),
        'forecast_solar': (request_data or {}).get('forecast_solar'),
        'forecast_wind': (request_data or {}).get('forecast_wind'),
        'forecast_rain': (request_data or {}).get('forecast_rain'),
        'forecast_cloud': (request_data or {}).get('forecast_cloud'),
        'belnder_forecast': (request_data or {}).get('belnder_forecast'),
        'is_holiday': (request_data or {}).get('is_holiday'),
        'season': (request_data or {}).get('season'),
        'days': (request_data or {}).get('days')
        or (request_data or {}).get('prediction_days')
        or (request_data or {}).get('timeframe'),
    }

    try:
        forecast_row = LoadForecast(
            location=location,
            forecast_datetime=datetime.now(),
            horizon_hours=horizon_hours,
            method=method,
            predicted_load_mw=float(predicted),
        )
        db.session.add(forecast_row)
        db.session.flush()

        audit_row = LoadForecastAudit(
            forecast_id=forecast_row.id,
            region=(location or 'default').strip().lower(),
            model_path=model_path,
            model_version=model_version,
            features_hash=_hash_payload(features_payload),
            request_fingerprint=_hash_payload(request_data or {}),
            actor_type=actor_type,
            actor_id=actor_id,
        )
        db.session.add(audit_row)
        db.session.commit()

        return {
            'forecast_id': forecast_row.id,
            'forecast_datetime': forecast_row.forecast_datetime.isoformat() if forecast_row.forecast_datetime else None,
            'horizon_hours': forecast_row.horizon_hours,
            'model_path': audit_row.model_path,
            'model_version': audit_row.model_version,
            'features_hash': audit_row.features_hash,
        }
    except Exception as exc:
        db.session.rollback()
        logger.warning('⚠️ Failed to persist forecast ledger entry: %s', exc)
        return None


# ---------------------------------------------------------------------------
# Electricity load models
"""Electricity load model services.

The legacy GradientBoosting artifact has been retired.
Primary traffic is routed between RandomForest and canary artifacts.
"""


def _get_rf_electricity_model():
    """Lazy import for the RandomForest model service (now primary)."""
    try:
        from backend.random_forest_electricity_service import rf_electricity_model
        return rf_electricity_model
    except Exception as exc:
        logger.error(
            "⚡ Could not load random_forest_electricity_service: %s", exc
        )
        return None


def _get_primary_electricity_model():
    """Return the primary electricity model service based on env-configured priority.

    ELECTRICITY_PRIMARY_SOURCE supports:
      - rf (default)
      - canary
    """
    preferred = os.getenv("ELECTRICITY_PRIMARY_SOURCE", "rf").strip().lower()
    logger.debug("Electricity model selection: preferred=%s", preferred)

    def _is_ready(model):
        return model is not None and model.is_available()

    if preferred == "canary":
        canary = _get_canary_electricity_model()
        rf = _get_rf_electricity_model()

        if _is_ready(canary):
            return canary
        if _is_ready(rf):
            return rf
        return canary or rf

    # Default: RF primary, then canary.
    rf = _get_rf_electricity_model()
    canary = _get_canary_electricity_model()

    if _is_ready(rf):
        return rf
    if _is_ready(canary):
        return canary
    return rf or canary


_CANARY_ELECTRICITY_MODEL = None


def _get_canary_electricity_model():
    """Lazy model service for canary artifact side-by-side evaluation."""
    global _CANARY_ELECTRICITY_MODEL
    try:
        if _CANARY_ELECTRICITY_MODEL is None:
            from backend.electricity_model_service import ElectricityModelService

            canary_path = os.getenv('ELECTRICITY_CANARY_MODEL_PATH', 'data/electricity_load_model_v2.pkl')
            _CANARY_ELECTRICITY_MODEL = ElectricityModelService(pkl_path=canary_path)
        return _CANARY_ELECTRICITY_MODEL
    except Exception as exc:
        logger.error("⚡ Could not load canary electricity_model_service: %s", exc)
        return None


def _record_electricity_prediction_observability(result: dict, request_data: dict, default_method: str) -> None:
    """Capture prediction events for drift monitoring and retrain policy."""
    if not (PRODUCTION_GUARDS and observability and isinstance(result, dict)):
        return
    if not result.get("success"):
        return

    try:
        predicted = result.get("predicted_avg_mw")
        if predicted is None:
            predicted = result.get("predicted_load_mw")
        if predicted is None:
            return

        observability.record_load_prediction(
            region=(
                result.get("model_region")
                or request_data.get("location")
                or request_data.get("region")
                or "default"
            ),
            predicted_load_mw=float(predicted),
            actual_load_mw=request_data.get("actual_load_mw"),
            forecast_id=_as_int(result.get("forecast_id")),
            forecast_datetime=result.get("forecast_datetime"),
            horizon_hours=_as_int(result.get("horizon_hours")),
            degraded_mode=bool(result.get("degraded_mode")),
            method=result.get("method") or default_method,
            features={
                "forecast_temp": request_data.get("forecast_temp"),
                "forecast_humidity": request_data.get("forecast_humidity"),
                "forecast_solar": request_data.get("forecast_solar"),
                "forecast_wind": request_data.get("forecast_wind"),
                "forecast_rain": request_data.get("forecast_rain"),
                "forecast_cloud": request_data.get("forecast_cloud"),
                "belnder_forecast": request_data.get("belnder_forecast"),
                "is_holiday": request_data.get("is_holiday"),
                "days": request_data.get("days"),
            },
        )
    except Exception as obs_exc:
        logger.warning("⚠️ Failed to record electricity observability trace: %s", obs_exc)


register_electricity_routes(
    api,
    get_primary_electricity_model=lambda: _get_primary_electricity_model(),
    get_canary_electricity_model=lambda: _get_canary_electricity_model(),
    get_rf_electricity_model=lambda: _get_rf_electricity_model(),
    persist_forecast_ledger_entry=lambda **kwargs: _persist_forecast_ledger_entry(**kwargs),
    record_electricity_prediction_observability=lambda **kwargs: _record_electricity_prediction_observability(**kwargs),
    get_websocket_service=lambda: websocket_service,
)


register_scraper_routes(api)
register_monitoring_routes(api)
