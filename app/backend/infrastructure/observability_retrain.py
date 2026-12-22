"""Retrain policy evaluation and DB hydration for observability state.

Evaluates drift breach thresholds, decides whether retraining should
trigger, records retrain outcomes, and restores state from the DB on
boot.

Used exclusively via composition from ``MLObservabilityService``.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ml.monitoring import drift_detection as _dd

if TYPE_CHECKING:
    from app.backend.infrastructure.ml_observability import MLObservabilityService

logger = logging.getLogger(__name__)


class RetrainPolicy:
    """Drift-based retrain policy evaluation and state persistence."""

    def __init__(self, parent: MLObservabilityService) -> None:
        self._p = parent

    def evaluate_retrain_need(self, region: str = "all") -> Dict:
        with self._p._lock:
            if region and region.lower() != "all":
                target_regions = [(region or "default").strip().lower()]
            else:
                target_regions = sorted(self._p._drift_windows_by_region.keys())

            decision = _dd.evaluate_retrain_decision(
                target_regions,
                self._p._drift_windows_by_region,
                self._p._reference_profiles_by_region,
                self._p._drift_state_by_region,
                self._p._drift_reference_min,
                {"feature": self._p._feature_drift_threshold,
                 "prediction": self._p._prediction_drift_threshold,
                 "error": self._p._error_drift_threshold},
                self._p._required_consecutive_breaches,
                self._p._retrain_cooldown_seconds,
            )
            self._p._last_retrain_check = decision
            self._persist_state_snapshot_locked()
            return decision

    def register_retrain_result(
        self,
        region: str,
        success: bool,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        region_key = (region or "default").strip().lower()
        event = {
            "region": region_key,
            "success": bool(success),
            "details": details or {},
            "timestamp": datetime.now().isoformat(),
        }

        with self._p._lock:
            self._p._retrain_events.append(event)
            if len(self._p._retrain_events) > 200:
                self._p._retrain_events = self._p._retrain_events[-200:]

            if success:
                state = self._p._drift_state_by_region.setdefault(
                    region_key,
                    {"consecutive_breaches": 0, "last_triggered_at": None},
                )
                state["consecutive_breaches"] = 0

            self._persist_state_snapshot_locked()

    def get_retrain_status(self) -> Dict:
        with self._p._lock:
            state_snapshot = {
                region: {
                    "consecutive_breaches": info.get("consecutive_breaches", 0),
                    "last_triggered_at": info.get("last_triggered_at"),
                }
                for region, info in self._p._drift_state_by_region.items()
            }
            return {
                "last_check": self._p._last_retrain_check,
                "drift_state": state_snapshot,
                "recent_retrain_events": list(self._p._retrain_events[-20:]),
                "tracked_regions": sorted(self._p._drift_windows_by_region.keys()),
                "hydration": dict(self._p._last_hydration_meta),
            }

    def hydrate_state_from_db(self, max_records: Optional[int] = None) -> Dict[str, Any]:
        safe_limit = int(max_records or os.getenv("OBSERVABILITY_HYDRATE_MAX_RECORDS", "4000"))

        # Hydration runs at startup, so a missing or unreachable DB must degrade
        # to empty in-memory state rather than prevent the service from booting.
        try:
            rebuilt_by_region = _dd.load_predictions_from_db(safe_limit)
            snapshot_payload = _dd.load_state_snapshot_from_db()
        except Exception as exc:
            logger.warning("Observability hydration skipped: %s", exc)
            return {
                "success": False,
                "hydrated": False,
                "reason": f"db_unavailable: {exc}",
                "records_loaded": 0,
            }

        total_rows = sum(len(v) for v in rebuilt_by_region.values())

        with self._p._lock:
            self._p._drift_windows_by_region = {}
            for region_key, entries in rebuilt_by_region.items():
                self._p._drift_windows_by_region[region_key] = entries[-self._p._drift_window_size:]

            self._p._reference_profiles_by_region = (
                snapshot_payload.get("reference_profiles")
                if isinstance(snapshot_payload.get("reference_profiles"), dict)
                else {}
            )
            self._p._drift_state_by_region = (
                snapshot_payload.get("drift_state")
                if isinstance(snapshot_payload.get("drift_state"), dict)
                else {}
            )

            retrain_events = snapshot_payload.get("retrain_events")
            self._p._retrain_events = retrain_events[-200:] if isinstance(retrain_events, list) else []

            self._p._last_retrain_check = (
                snapshot_payload.get("last_retrain_check")
                if isinstance(snapshot_payload.get("last_retrain_check"), dict)
                else None
            )

            self._p._last_hydration_meta = {
                "hydrated": True,
                "hydrated_at": datetime.now().isoformat(),
                "records_loaded": total_rows,
                "regions_loaded": sorted(self._p._drift_windows_by_region.keys()),
            }

        return {
            "success": True,
            "hydrated": True,
            "records_loaded": total_rows,
            "regions_loaded": sorted(rebuilt_by_region.keys()),
        }

    def _persist_state_snapshot_locked(self) -> None:
        _dd.persist_state_snapshot(
            self._p._reference_profiles_by_region,
            self._p._drift_state_by_region,
            self._p._retrain_events,
            self._p._last_retrain_check,
        )
