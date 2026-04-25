from flask import request
from backend.models import (
    db,
    ServiceReplayNonceGuard,
    ServicePrincipalAuditLog,
)
from backend.helpers.utils import as_iso_datetime, hash_payload
import json
import logging
import os
from datetime import datetime, timedelta
import threading
import time
from typing import Optional, Any, Dict, List

logger = logging.getLogger(__name__)

_SERVICE_REPLAY_LOCK = threading.Lock()
_SERVICE_REPLAY_CACHE: Dict[str, float] = {}
_SERVICE_AUDIT_FALLBACK: List[Dict[str, Any]] = []


def _parse_service_request_timestamp(raw_value: Any) -> Optional[datetime]:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None

    try:
        if text.isdigit():
            return datetime.utcfromtimestamp(int(text))
        as_float = float(text)
        if as_float > 1_000_000_000:
            return datetime.utcfromtimestamp(as_float)
    except (TypeError, ValueError, OverflowError):
        pass

    return as_iso_datetime(text)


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


def validate_service_replay_guard(actor: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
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

    request_hash = hash_payload({
        'service_name': service_name,
        'path': request.path,
        'method': request.method,
        'payload': payload or {},
        'timestamp': request_ts.isoformat(),
    })

    expires_at = now + timedelta(seconds=window_seconds)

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


def record_service_principal_audit(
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
