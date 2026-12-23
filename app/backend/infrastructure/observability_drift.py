"""Drift monitoring for electricity load predictions.

Manages per-region prediction windows, matches actual load observations
to predictions, and computes business-facing forecast health KPIs.

Used exclusively via composition from ``MLObservabilityService``.
"""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ml.monitoring import drift_detection as _dd

if TYPE_CHECKING:
    from app.backend.infrastructure.ml_observability import MLObservabilityService

logger = logging.getLogger(__name__)


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_iso_datetime(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None).isoformat()
    except ValueError:
        return None


class DriftMonitor:
    """Drift recording, actual-load matching, and forecast health metrics."""

    def __init__(self, parent: MLObservabilityService) -> None:
        self._p = parent

    def _prune_window_locked(self, region_key: str) -> List[Dict]:
        """Trim a region's window by age, then by a hard size backstop.

        Matching a forecast to its actual takes as long as the horizon, so the
        window must be retained by time rather than by count: a purely
        count-based cap let a busy day evict predictions before their actuals
        ever arrived. Callers must already hold ``self._p._lock``.
        """
        window = self._p._drift_windows_by_region.get(region_key)
        if not window:
            return window or []

        cutoff = datetime.now() - timedelta(days=self._p._drift_retention_days)

        # Entries are appended chronologically, so expired ones are a prefix.
        expired = 0
        for item in window:
            ts = item.get("ts")
            if not ts:
                break
            try:
                if datetime.fromisoformat(str(ts).replace("Z", "+00:00")).replace(tzinfo=None) >= cutoff:
                    break
            except ValueError:
                break
            expired += 1

        if expired:
            del window[:expired]

        # Memory backstop for a region that receives more than the retention
        # window can hold.
        if len(window) > self._p._drift_window_size:
            del window[: len(window) - self._p._drift_window_size]

        return window

    def record_load_prediction(
        self,
        region: str,
        predicted_load_mw: float,
        features: Optional[Dict[str, Any]] = None,
        actual_load_mw: Optional[float] = None,
        forecast_id: Optional[int] = None,
        forecast_datetime: Optional[str] = None,
        horizon_hours: Optional[int] = None,
        degraded_mode: bool = False,
        method: str = "unknown",
        persist: bool = True,
    ) -> Optional[Dict[str, Any]]:
        region_key = (region or "default").strip().lower()
        predicted = _to_float(predicted_load_mw)
        if predicted is None:
            return None

        feature_payload = {}
        for key, value in (features or {}).items():
            num = _to_float(value)
            if num is not None:
                feature_payload[str(key)] = num

        actual = _to_float(actual_load_mw)
        error_pct = None
        if actual is not None and actual > 0:
            error_pct = abs(actual - predicted) / actual

        entry = {
            "ts": datetime.now().isoformat(),
            "predicted_load_mw": predicted,
            "actual_load_mw": actual,
            "error_pct": error_pct,
            "forecast_id": int(forecast_id) if _to_float(forecast_id) is not None else None,
            "forecast_datetime": _to_iso_datetime(forecast_datetime),
            "horizon_hours": int(horizon_hours) if _to_float(horizon_hours) is not None else None,
            "features": feature_payload,
            "degraded_mode": bool(degraded_mode),
            "method": method,
        }

        with self._p._lock:
            window = self._p._drift_windows_by_region.setdefault(region_key, [])
            window.append(entry)
            window = self._prune_window_locked(region_key)

            existing_profile = self._p._reference_profiles_by_region.get(region_key)
            reference_min = self._p._drift_reference_min

            if existing_profile is None and len(window) >= reference_min:
                self._p._reference_profiles_by_region[region_key] = self._build_reference_profile(
                    window[:reference_min]
                )
                logger.info("Drift reference profile initialized for region=%s", region_key)
            elif (
                existing_profile is not None
                and existing_profile.get("error_mean") is None
                and error_pct is not None
            ):
                # The profile latches once. If it was built from prediction-only
                # entries it carries no error baseline, which would disable the
                # error-drift signal permanently. Rebuild it from matched
                # predicted/actual pairs as soon as enough exist.
                #
                # Only scan when THIS entry contributes a matched pair: a
                # prediction-only entry cannot change the count, and scanning a
                # 20k window on every recorded slot would hold the lock that
                # also serializes tracing and the metrics endpoint.
                matched = [e for e in window if _to_float(e.get("error_pct")) is not None]
                if len(matched) >= reference_min:
                    self._p._reference_profiles_by_region[region_key] = self._build_reference_profile(
                        matched[:reference_min]
                    )
                    logger.info(
                        "Drift reference profile rebuilt with error baseline for region=%s",
                        region_key,
                    )

        if persist:
            self._persist_prediction_record(region_key=region_key, entry=entry)

        # Returned so a caller recording many rows can batch the DB write
        # itself rather than paying one session and commit per row.
        return entry

    def record_actual_load_observation(
        self,
        region: str,
        actual_load_mw: float,
        predicted_load_mw: Optional[float] = None,
        forecast_id: Optional[int] = None,
        forecast_datetime: Optional[str] = None,
        horizon_hours: Optional[int] = None,
        method: str = "actual_submission",
        features: Optional[Dict[str, Any]] = None,
        degraded_mode: bool = False,
    ) -> Dict[str, Any]:
        region_key = (region or "default").strip().lower()
        actual = _to_float(actual_load_mw)
        if actual is None or actual <= 0:
            return {
                "success": False,
                "error": "actual_load_mw must be a positive numeric value",
                "region": region_key,
            }

        predicted = _to_float(predicted_load_mw)
        forecast_id_int = int(forecast_id) if _to_float(forecast_id) is not None else None
        forecast_datetime_iso = _to_iso_datetime(forecast_datetime)
        horizon_hours_int = int(horizon_hours) if _to_float(horizon_hours) is not None else None
        matched_existing = False
        match_method = "new_entry"

        with self._p._lock:
            window = self._p._drift_windows_by_region.setdefault(region_key, [])

            if forecast_id_int is not None:
                for entry in reversed(window):
                    entry_forecast_id = entry.get("forecast_id")
                    entry_actual = _to_float(entry.get("actual_load_mw"))
                    entry_pred = _to_float(entry.get("predicted_load_mw"))
                    if entry_actual is not None:
                        continue
                    if entry_forecast_id is None or int(entry_forecast_id) != forecast_id_int:
                        continue
                    if entry_pred is None:
                        continue
                    predicted = entry_pred
                    entry["actual_load_mw"] = actual
                    entry["error_pct"] = abs(actual - predicted) / actual
                    entry["actual_recorded_at"] = datetime.now().isoformat()
                    entry["actual_source_method"] = method
                    matched_existing = True
                    match_method = "forecast_id"
                    break
            elif forecast_datetime_iso and horizon_hours_int is not None:
                for entry in reversed(window):
                    entry_dt = _to_iso_datetime(entry.get("forecast_datetime"))
                    entry_h = _to_float(entry.get("horizon_hours"))
                    entry_actual = _to_float(entry.get("actual_load_mw"))
                    entry_pred = _to_float(entry.get("predicted_load_mw"))
                    if entry_actual is not None:
                        continue
                    if entry_dt != forecast_datetime_iso:
                        continue
                    if entry_h is None or int(entry_h) != horizon_hours_int:
                        continue
                    if entry_pred is None:
                        continue
                    predicted = entry_pred
                    entry["actual_load_mw"] = actual
                    entry["error_pct"] = abs(actual - predicted) / actual
                    entry["actual_recorded_at"] = datetime.now().isoformat()
                    entry["actual_source_method"] = method
                    matched_existing = True
                    match_method = "composite_key"
                    break
            elif predicted is None:
                for entry in reversed(window):
                    entry_pred = _to_float(entry.get("predicted_load_mw"))
                    entry_actual = _to_float(entry.get("actual_load_mw"))
                    if entry_pred is None or entry_actual is not None:
                        continue
                    predicted = entry_pred
                    entry["actual_load_mw"] = actual
                    entry["error_pct"] = abs(actual - predicted) / actual
                    entry["actual_recorded_at"] = datetime.now().isoformat()
                    entry["actual_source_method"] = method
                    matched_existing = True
                    match_method = "latest_unmatched_fallback"
                    break

        if not matched_existing:
            # The prediction was very likely recorded by the API process, whose
            # drift window this process cannot see. Match against the persisted
            # row before falling back to inserting a new entry, otherwise every
            # forecast made after this process booted becomes a duplicate.
            db_match = _dd.match_prediction_record_in_db(
                region_key=region_key,
                actual_load_mw=actual,
                forecast_id=forecast_id_int,
                forecast_datetime=forecast_datetime_iso,
                horizon_hours=horizon_hours_int,
                method=method,
            )
            if db_match:
                predicted = db_match["predicted_load_mw"]
                match_method = db_match["match_method"]
                matched_existing = True

                # Mirror the matched pair into this process's window so drift
                # and health metrics see it without waiting for a restart.
                with self._p._lock:
                    window = self._p._drift_windows_by_region.setdefault(region_key, [])
                    window.append({
                        "ts": datetime.now().isoformat(),
                        "predicted_load_mw": predicted,
                        "actual_load_mw": actual,
                        "error_pct": db_match["error_pct"],
                        "forecast_id": db_match.get("forecast_id"),
                        "forecast_datetime": db_match.get("forecast_datetime"),
                        "horizon_hours": db_match.get("horizon_hours"),
                        "features": {},
                        "degraded_mode": bool(degraded_mode),
                        "method": method,
                        "actual_recorded_at": datetime.now().isoformat(),
                        "actual_source_method": method,
                    })
                    self._prune_window_locked(region_key)

        if predicted is None:
            return {
                "success": False,
                "error": "No unmatched prediction found for region; provide predicted_load_mw explicitly",
                "region": region_key,
            }

        if not matched_existing:
            self.record_load_prediction(
                region=region_key,
                predicted_load_mw=predicted,
                actual_load_mw=actual,
                forecast_id=forecast_id_int,
                forecast_datetime=forecast_datetime_iso,
                horizon_hours=horizon_hours_int,
                features=features,
                degraded_mode=degraded_mode,
                method=method,
            )

        return {
            "success": True,
            "region": region_key,
            "predicted_load_mw": predicted,
            "actual_load_mw": actual,
            "forecast_id": forecast_id_int,
            "forecast_datetime": forecast_datetime_iso,
            "horizon_hours": horizon_hours_int,
            "match_method": match_method,
            "error_pct": round(abs(actual - predicted) / actual, 6),
            "matched_existing_prediction": matched_existing,
            "recorded_at": datetime.now().isoformat(),
        }

    def compute_forecast_health_metrics(
        self,
        region: str = "all",
        window_size: int = 200,
        high_load_quantile: float = 0.90,
        max_age_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        region_key = (region or "all").strip().lower()
        window_size = max(int(window_size or 1), 1)
        high_load_quantile = min(max(float(high_load_quantile), 0.5), 0.99)

        if max_age_hours is None:
            max_age_hours = float(os.getenv("HEALTH_MAX_AGE_HOURS", "168"))
        cutoff = datetime.now() - timedelta(hours=max(0.1, float(max_age_hours)))

        with self._p._lock:
            if region_key == "all":
                rows = []
                for values in self._p._drift_windows_by_region.values():
                    rows.extend(values)
            else:
                rows = list(self._p._drift_windows_by_region.get(region_key, []))

        valid_rows = []
        for row in rows:
            predicted = _to_float(row.get("predicted_load_mw"))
            actual = _to_float(row.get("actual_load_mw"))
            if predicted is None or actual is None or actual <= 0:
                continue
            ts_str = row.get("ts")
            if ts_str:
                try:
                    row_dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).replace(tzinfo=None)
                    if row_dt < cutoff:
                        continue
                except (ValueError, TypeError):
                    pass
            valid_rows.append(
                {
                    "predicted": predicted,
                    "actual": actual,
                    "degraded_mode": bool(row.get("degraded_mode")),
                }
            )

        if not valid_rows:
            return {
                "available": False,
                "region": region_key,
                "sample_count": 0,
                "message": "No matched predicted/actual records available within the recency window",
                "generated_at": datetime.now().isoformat(),
            }

        recent = valid_rows[-window_size:]
        sample_count = len(recent)

        errors_mw = [row["predicted"] - row["actual"] for row in recent]
        abs_errors_mw = [abs(v) for v in errors_mw]
        ape_pct = [(abs(row["predicted"] - row["actual"]) / row["actual"]) * 100.0 for row in recent]

        sorted_actuals = sorted(row["actual"] for row in recent)
        q_index = int((len(sorted_actuals) - 1) * high_load_quantile)
        high_load_threshold = sorted_actuals[q_index]
        high_load_rows = [row for row in recent if row["actual"] >= high_load_threshold]

        peak_error_pct = 0.0
        high_load_miss_rate_pct = 0.0
        high_load_insufficient = False
        min_high_load_samples = max(5, int(sample_count * 0.05))
        if high_load_rows:
            peak_error_pct = sum(
                (abs(row["predicted"] - row["actual"]) / row["actual"]) * 100.0
                for row in high_load_rows
            ) / len(high_load_rows)

            misses = sum(1 for row in high_load_rows if row["predicted"] < high_load_threshold)
            if len(high_load_rows) >= min_high_load_samples:
                high_load_miss_rate_pct = (misses / len(high_load_rows)) * 100.0
            else:
                high_load_miss_rate_pct = (misses / len(high_load_rows)) * 100.0
                high_load_insufficient = True

        bias_mw = sum(errors_mw) / sample_count
        bias_pct = (sum((row["predicted"] - row["actual"]) / row["actual"] for row in recent) / sample_count) * 100.0
        mape_pct = sum(ape_pct) / sample_count
        rmse_mw = math.sqrt(sum(err * err for err in errors_mw) / sample_count)
        degraded_share_pct = (sum(1 for row in recent if row["degraded_mode"]) / sample_count) * 100.0

        return {
            "available": True,
            "region": region_key,
            "sample_count": sample_count,
            "window_size": window_size,
            "high_load_quantile": high_load_quantile,
            "high_load_threshold_mw": round(high_load_threshold, 3),
            "peak_error_pct": round(peak_error_pct, 3),
            "bias_mw": round(bias_mw, 3),
            "bias_pct": round(bias_pct, 3),
            "high_load_miss_rate_pct": round(high_load_miss_rate_pct, 3),
            "high_load_insufficient_sample": high_load_insufficient,
            "high_load_sample_count": len(high_load_rows),
            "mape_pct": round(mape_pct, 3),
            "mae_mw": round(sum(abs_errors_mw) / sample_count, 3),
            "rmse_mw": round(rmse_mw, 3),
            "under_forecast_rate_pct": round((sum(1 for v in errors_mw if v < 0) / sample_count) * 100.0, 3),
            "over_forecast_rate_pct": round((sum(1 for v in errors_mw if v > 0) / sample_count) * 100.0, 3),
            "degraded_share_pct": round(degraded_share_pct, 3),
            "generated_at": datetime.now().isoformat(),
        }

    def _build_reference_profile(self, entries: List[Dict]) -> Dict:
        return _dd.build_reference_profile(entries)

    def _compute_region_drift(self, region_key: str) -> Optional[Dict]:
        return _dd.compute_region_drift(
            region_key,
            self._p._reference_profiles_by_region.get(region_key),
            self._p._drift_windows_by_region.get(region_key, []),
            self._p._drift_reference_min,
            {"feature": self._p._feature_drift_threshold,
             "prediction": self._p._prediction_drift_threshold,
             "error": self._p._error_drift_threshold},
        )

    def _persist_prediction_record(self, region_key: str, entry: Dict[str, Any]) -> None:
        _dd.persist_prediction_record(region_key, entry)
