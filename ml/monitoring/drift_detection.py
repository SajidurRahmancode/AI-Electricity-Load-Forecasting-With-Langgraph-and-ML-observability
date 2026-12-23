"""Drift detection, retrain policy logic, and observability DB persistence.

Extracted from MLObservabilityService. All functions are standalone — they
accept explicit state arguments instead of reading from ``self``.
Lock acquisition stays in the service class wrappers.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None

logger = logging.getLogger(__name__)


# ── Pure computation ──────────────────────────────────────────────────────────

def build_reference_profile(entries: List[Dict]) -> Dict:
    """Build baseline profile from a stable historical slice."""
    pred_values = [e["predicted_load_mw"] for e in entries if _to_float(e.get("predicted_load_mw")) is not None]
    error_values = [e["error_pct"] for e in entries if _to_float(e.get("error_pct")) is not None]

    feature_by_key: Dict[str, List[float]] = {}
    for row in entries:
        for key, value in (row.get("features") or {}).items():
            if _to_float(value) is None:
                continue
            feature_by_key.setdefault(key, []).append(float(value))

    feature_profile: Dict[str, Dict[str, float]] = {}
    for key, values in feature_by_key.items():
        if not values:
            continue
        mean_val = float(sum(values) / len(values))
        variance = sum((x - mean_val) ** 2 for x in values) / max(len(values), 1)
        std_val = math.sqrt(max(variance, 0.0))
        feature_profile[key] = {"mean": mean_val, "std": std_val}

    pred_mean = float(sum(pred_values) / len(pred_values)) if pred_values else 0.0
    pred_var = sum((x - pred_mean) ** 2 for x in pred_values) / max(len(pred_values), 1) if pred_values else 0.0
    pred_std = math.sqrt(max(pred_var, 0.0))

    err_mean = float(sum(error_values) / len(error_values)) if error_values else None
    err_std = None
    if error_values:
        err_var = sum((x - err_mean) ** 2 for x in error_values) / max(len(error_values), 1)
        err_std = math.sqrt(max(err_var, 0.0))

    return {
        "created_at": datetime.now().isoformat(),
        "sample_size": len(entries),
        "prediction_mean": pred_mean,
        "prediction_std": pred_std,
        "error_mean": err_mean,
        "error_std": err_std,
        "features": feature_profile,
    }


def compute_region_drift(
    region_key: str,
    reference: Optional[Dict],
    window: List[Dict],
    drift_reference_min: int,
    thresholds: Dict[str, float],
) -> Optional[Dict]:
    """Compute drift scores for a single region.

    ``thresholds`` must contain keys: ``feature``, ``prediction``, ``error``.
    """
    if not reference or len(window) < drift_reference_min:
        return None

    recent = window[-drift_reference_min:]
    recent_pred = [e["predicted_load_mw"] for e in recent if _to_float(e.get("predicted_load_mw")) is not None]
    if not recent_pred:
        return None

    recent_pred_mean = float(sum(recent_pred) / len(recent_pred))
    pred_den = max(reference.get("prediction_std") or 0.0, abs(reference.get("prediction_mean") or 0.0) * 0.05, 1.0)
    prediction_drift = abs(recent_pred_mean - (reference.get("prediction_mean") or 0.0)) / pred_den

    feature_scores: List[float] = []
    per_feature: Dict[str, float] = {}
    reference_features = reference.get("features", {})
    for feature_name, stats in reference_features.items():
        values = []
        for row in recent:
            raw = (row.get("features") or {}).get(feature_name)
            num = _to_float(raw)
            if num is not None:
                values.append(num)
        if not values:
            continue
        cur_mean = float(sum(values) / len(values))
        ref_mean = float(stats.get("mean", 0.0))
        ref_std = float(stats.get("std", 0.0))
        den = max(ref_std, abs(ref_mean) * 0.10, 1.0)
        score = abs(cur_mean - ref_mean) / den
        feature_scores.append(score)
        per_feature[feature_name] = round(score, 4)

    feature_drift = float(sum(feature_scores) / len(feature_scores)) if feature_scores else 0.0

    recent_errors = [e["error_pct"] for e in recent if _to_float(e.get("error_pct")) is not None]
    error_drift = None
    if recent_errors and reference.get("error_mean") is not None:
        cur_err = float(sum(recent_errors) / len(recent_errors))
        ref_err = float(reference.get("error_mean") or 0.0)
        den = max(float(reference.get("error_std") or 0.0), max(ref_err, 0.01) * 0.30, 0.01)
        error_drift = abs(cur_err - ref_err) / den

    breaches: List[str] = []
    if feature_drift >= thresholds["feature"]:
        breaches.append("feature_drift")
    if prediction_drift >= thresholds["prediction"]:
        breaches.append("prediction_drift")
    if error_drift is not None and error_drift >= thresholds["error"]:
        breaches.append("error_drift")

    degraded_rate = sum(1 for r in recent if r.get("degraded_mode")) / len(recent)

    return {
        "region": region_key,
        "window_size": len(recent),
        "feature_drift_score": round(feature_drift, 4),
        "prediction_drift_score": round(prediction_drift, 4),
        "error_drift_score": round(error_drift, 4) if error_drift is not None else None,
        "degraded_rate": round(degraded_rate, 4),
        "breaches": breaches,
        "per_feature_scores": per_feature,
        "thresholds": dict(thresholds),
        "generated_at": datetime.now().isoformat(),
    }


def evaluate_retrain_decision(
    target_regions: List[str],
    drift_windows: Dict[str, List[Dict]],
    reference_profiles: Dict[str, Dict],
    drift_state: Dict[str, Dict],
    drift_reference_min: int,
    thresholds: Dict[str, float],
    required_consecutive_breaches: int,
    retrain_cooldown_seconds: int,
) -> Dict:
    """Pure retrain-need evaluation. Mutates ``drift_state`` in place."""
    now = time.time()
    region_reports: List[Dict] = []
    triggered_regions: List[str] = []

    for region_key in target_regions:
        reference = reference_profiles.get(region_key)
        window = drift_windows.get(region_key, [])
        drift = compute_region_drift(region_key, reference, window, drift_reference_min, thresholds)
        if drift is None:
            continue

        state = drift_state.setdefault(
            region_key,
            {"consecutive_breaches": 0, "last_triggered_at": None},
        )

        if drift["breaches"]:
            state["consecutive_breaches"] += 1
        else:
            state["consecutive_breaches"] = 0

        last_triggered = state.get("last_triggered_at")
        cooldown_elapsed = (
            True
            if last_triggered is None
            else (now - float(last_triggered)) >= retrain_cooldown_seconds
        )

        should_trigger = (
            bool(drift["breaches"])
            and state["consecutive_breaches"] >= required_consecutive_breaches
            and cooldown_elapsed
        )

        if should_trigger:
            triggered_regions.append(region_key)
            state["last_triggered_at"] = now

        region_reports.append({**drift, "consecutive_breaches": state["consecutive_breaches"], "triggered": should_trigger})

    return {
        "trigger_retrain": bool(triggered_regions),
        "regions_triggered": triggered_regions,
        "required_consecutive_breaches": required_consecutive_breaches,
        "cooldown_seconds": retrain_cooldown_seconds,
        "region_reports": region_reports,
        "generated_at": datetime.now().isoformat(),
    }


# ── DB persistence ────────────────────────────────────────────────────────────

def _build_prediction_row(region_key: str, entry: Dict[str, Any]):
    """Map one in-memory drift entry to an ObservabilityPredictionRecord."""
    from app.backend.models.observability import ObservabilityPredictionRecord

    recorded_at = datetime.now()
    try:
        raw_ts = entry.get("ts")
        if raw_ts:
            recorded_at = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        recorded_at = datetime.now()

    forecast_datetime = None
    try:
        raw_forecast_dt = entry.get("forecast_datetime")
        if raw_forecast_dt:
            forecast_datetime = datetime.fromisoformat(str(raw_forecast_dt).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        forecast_datetime = None

    return ObservabilityPredictionRecord(
        region=(region_key or "default").strip().lower(),
        forecast_id=int(entry.get("forecast_id")) if _to_float(entry.get("forecast_id")) is not None else None,
        forecast_datetime=forecast_datetime,
        horizon_hours=int(entry.get("horizon_hours")) if _to_float(entry.get("horizon_hours")) is not None else None,
        predicted_load_mw=float(_to_float(entry.get("predicted_load_mw")) or 0.0),
        actual_load_mw=_to_float(entry.get("actual_load_mw")),
        error_pct=_to_float(entry.get("error_pct")),
        features_json=json.dumps(entry.get("features") or {}, sort_keys=True),
        degraded_mode=bool(entry.get("degraded_mode")),
        method=str(entry.get("method") or "unknown"),
        recorded_at=recorded_at,
    )


def persist_prediction_record(region_key: str, entry: Dict[str, Any]) -> None:
    """Persist one prediction/actual row for restart-safe observability state."""
    persist_prediction_records(region_key, [entry])


def persist_prediction_records(region_key: str, entries: List[Dict[str, Any]]) -> None:
    """Persist several prediction rows in a single session and commit.

    A multi-day forecast records one row per hour; inserting each in its own
    session turned a single insert into dozens of open/insert/commit cycles
    inside the request path.
    """
    if os.getenv("OBSERVABILITY_DB_PERSIST", "true").strip().lower() != "true":
        return
    if not entries:
        return

    try:
        from app.backend.models import SessionLocal

        rows = [_build_prediction_row(region_key, entry) for entry in entries]
        with SessionLocal() as db:
            db.add_all(rows)
            db.commit()
    except Exception as exc:
        logger.debug("Observability prediction persistence skipped: %s", exc)


def match_prediction_record_in_db(
    region_key: str,
    actual_load_mw: float,
    forecast_id: Optional[int] = None,
    forecast_datetime: Optional[Any] = None,
    horizon_hours: Optional[int] = None,
    method: str = "actual_submission",
) -> Optional[Dict[str, Any]]:
    """Attach an actual to a persisted prediction row and return the match.

    Predictions are recorded by the API process while actual-load ingestion
    runs in the worker process, and the drift windows are per-process. Without
    this DB-side match the worker never sees a forecast made after its own
    boot, so it would insert a duplicate row and leave the original prediction
    unmatched forever.

    Returns a dict with the predicted value when a row was updated, else None.
    """
    if os.getenv("OBSERVABILITY_DB_PERSIST", "true").strip().lower() != "true":
        return None
    if forecast_id is None and forecast_datetime is None:
        return None

    try:
        from app.backend.models import SessionLocal
        from app.backend.models.observability import ObservabilityPredictionRecord

        with SessionLocal() as db:
            query = db.query(ObservabilityPredictionRecord).filter(
                ObservabilityPredictionRecord.region == (region_key or "default").strip().lower(),
                ObservabilityPredictionRecord.actual_load_mw.is_(None),
            )

            if forecast_id is not None:
                query = query.filter(
                    ObservabilityPredictionRecord.forecast_id == int(forecast_id)
                )
                matched_by = "forecast_id_db"
            else:
                parsed_dt = forecast_datetime
                if not isinstance(parsed_dt, datetime):
                    try:
                        parsed_dt = datetime.fromisoformat(
                            str(forecast_datetime).replace("Z", "+00:00")
                        ).replace(tzinfo=None)
                    except ValueError:
                        return None
                query = query.filter(
                    ObservabilityPredictionRecord.forecast_datetime == parsed_dt
                )
                if horizon_hours is not None:
                    query = query.filter(
                        ObservabilityPredictionRecord.horizon_hours == int(horizon_hours)
                    )
                matched_by = "composite_key_db"

            row = query.order_by(ObservabilityPredictionRecord.recorded_at.desc()).first()
            if row is None:
                return None

            predicted = float(row.predicted_load_mw or 0.0)
            if predicted <= 0:
                return None

            row.actual_load_mw = float(actual_load_mw)
            row.error_pct = abs(float(actual_load_mw) - predicted) / float(actual_load_mw)
            db.commit()

            return {
                "predicted_load_mw": predicted,
                "error_pct": row.error_pct,
                "match_method": matched_by,
                "forecast_id": row.forecast_id,
                "forecast_datetime": row.forecast_datetime.isoformat() if row.forecast_datetime else None,
                "horizon_hours": row.horizon_hours,
            }
    except Exception as exc:
        logger.debug("Observability DB match skipped: %s", exc)
        return None


def persist_state_snapshot(
    reference_profiles: Dict,
    drift_state: Dict,
    retrain_events: List[Dict],
    last_retrain_check: Optional[Dict],
) -> None:
    """Persist drift/retrain state snapshot to DB."""
    if os.getenv("OBSERVABILITY_DB_PERSIST", "true").strip().lower() != "true":
        return

    try:
        from app.backend.models import SessionLocal
        from app.backend.models.observability import ObservabilityStateSnapshot

        payload = {
            "reference_profiles": reference_profiles,
            "drift_state": drift_state,
            "retrain_events": retrain_events[-200:],
            "last_retrain_check": last_retrain_check,
            "generated_at": datetime.now().isoformat(),
        }
        with SessionLocal() as db:
            row = db.query(ObservabilityStateSnapshot).filter_by(state_key="ml_observability").first()
            if row is None:
                row = ObservabilityStateSnapshot(
                    state_key="ml_observability",
                    state_json=json.dumps(payload, default=str),
                    updated_at=datetime.utcnow(),
                )
                db.add(row)
            else:
                row.state_json = json.dumps(payload, default=str)
                row.updated_at = datetime.utcnow()
            db.commit()
    except Exception as exc:
        logger.debug("Observability state snapshot persistence skipped: %s", exc)


def load_predictions_from_db(max_records: int) -> Dict[str, List[Dict[str, Any]]]:
    """Load prediction records from DB grouped by region."""
    try:
        from app.backend.models import SessionLocal
        from app.backend.models.observability import ObservabilityPredictionRecord
    except Exception as exc:
        logger.warning("Observability hydration models unavailable: %s", exc)
        return {}

    safe_limit = max(100, min(int(max_records), 20000))
    try:
        with SessionLocal() as db:
            # Take the NEWEST safe_limit rows: ordering ascending meant that
            # once the table grew past the limit, hydration permanently
            # restored the earliest history and never the recent predictions
            # the drift windows actually need.
            rows = (
                db.query(ObservabilityPredictionRecord)
                .order_by(ObservabilityPredictionRecord.recorded_at.desc())
                .limit(safe_limit)
                .all()
            )
            rows.reverse()  # back to chronological order for window rebuild
            # detach instances so we can use them outside session
            db.expunge_all()
    except Exception as exc:
        logger.warning("Failed reading observability prediction records: %s", exc)
        rows = []

    rebuilt: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        region_key = (row.region or "default").strip().lower()
        entry: Dict[str, Any] = {
            "ts": row.recorded_at.isoformat() if row.recorded_at else datetime.now().isoformat(),
            "predicted_load_mw": _to_float(row.predicted_load_mw),
            "actual_load_mw": _to_float(row.actual_load_mw),
            "error_pct": _to_float(row.error_pct),
            "forecast_id": row.forecast_id,
            "forecast_datetime": row.forecast_datetime.isoformat() if row.forecast_datetime else None,
            "horizon_hours": row.horizon_hours,
            "features": {},
            "degraded_mode": bool(row.degraded_mode),
            "method": row.method,
        }
        if row.features_json:
            try:
                parsed = json.loads(row.features_json)
                if isinstance(parsed, dict):
                    entry["features"] = parsed
            except Exception:
                pass
        rebuilt.setdefault(region_key, []).append(entry)
    return rebuilt


def load_state_snapshot_from_db() -> Dict[str, Any]:
    """Load the latest state snapshot from DB."""
    try:
        from app.backend.models import SessionLocal
        from app.backend.models.observability import ObservabilityStateSnapshot

        with SessionLocal() as db:
            snapshot = db.query(ObservabilityStateSnapshot).filter_by(
                state_key="ml_observability"
            ).first()
            if snapshot and snapshot.state_json:
                parsed = json.loads(snapshot.state_json)
                if isinstance(parsed, dict):
                    return parsed
    except Exception as exc:
        logger.warning("Failed reading observability state snapshot: %s", exc)
    return {}
