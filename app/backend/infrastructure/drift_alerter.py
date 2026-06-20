"""Drift detection alerting — fires webhook/log when overall_status flips to critical.

Tracks the last-known ``overall_status`` per region and triggers alerts
only on *transitions* (e.g. ok → critical, warning → critical) so that
repeated health checks at the same severity level don't spam.

Webhook delivery is best-effort — failures are logged but never block
the health endpoint response.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_MAX_ALERT_HISTORY = 50


class DriftAlerter:
    """State machine that fires alerts when forecast health flips to critical."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._previous_status: Dict[str, str] = {}
        self._alert_history: deque = deque(maxlen=_MAX_ALERT_HISTORY)
        self._last_alert_at: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_and_alert(
        self,
        region: str,
        status_flags: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Compare current status against previous and fire alert on critical transition.

        Returns the alert payload if an alert was fired, else ``None``.
        """
        current = (status_flags or {}).get("overall_status", "unknown")
        region_key = (region or "all").strip().lower()

        with self._lock:
            previous = self._previous_status.get(region_key, "unknown")
            self._previous_status[region_key] = current

        if current == "critical" and previous != "critical":
            alert = self._fire_alert(region_key, status_flags, previous)
            return alert

        return None

    def get_alert_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return recent alert history (newest first)."""
        with self._lock:
            items = list(self._alert_history)
        return items[-limit:][::-1]

    def get_config(self) -> Dict[str, Any]:
        """Return current alerter configuration for the config endpoint."""
        webhook_url = os.getenv("DRIFT_ALERT_WEBHOOK_URL", "")
        masked_url = ""
        if webhook_url:
            # Mask all but last 8 characters
            if len(webhook_url) > 12:
                masked_url = "***" + webhook_url[-8:]
            else:
                masked_url = "***"

        with self._lock:
            history = list(self._alert_history)
            last_at = self._last_alert_at
            status_snapshot = dict(self._previous_status)

        return {
            "webhook_configured": bool(webhook_url),
            "webhook_url_masked": masked_url,
            "last_alert_at": last_at,
            "alert_count": len(history),
            "current_status_by_region": status_snapshot,
            "recent_alerts": history[-20:][::-1],
        }

    def reset(self) -> None:
        """Clear all state (useful for testing)."""
        with self._lock:
            self._previous_status.clear()
            self._alert_history.clear()
            self._last_alert_at = None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fire_alert(
        self,
        region: str,
        status_flags: Dict[str, Any],
        previous_status: str,
    ) -> Dict[str, Any]:
        """Build alert payload, log it, and optionally POST to webhook."""
        now = datetime.now().isoformat()

        payload = {
            "alert_type": "drift_critical",
            "region": region,
            "overall_status": status_flags.get("overall_status", "critical"),
            "previous_status": previous_status,
            "active_alerts": status_flags.get("active_alerts", []),
            "flags": status_flags.get("flags", {}),
            "fired_at": now,
        }

        with self._lock:
            self._alert_history.append(payload)
            self._last_alert_at = now

        # Always log
        log.warning(
            "DRIFT ALERT: region=%s flipped %s -> critical | alerts=%s",
            region,
            previous_status,
            ", ".join(status_flags.get("active_alerts", [])),
        )

        # Webhook (best-effort, non-blocking)
        webhook_url = os.getenv("DRIFT_ALERT_WEBHOOK_URL", "").strip()
        if webhook_url:
            self._post_webhook(webhook_url, payload)

        return payload

    def _post_webhook(self, url: str, payload: Dict[str, Any]) -> None:
        """POST alert payload to webhook URL (best-effort)."""
        try:
            import urllib.request

            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                log.info(
                    "Drift alert webhook delivered: status=%d url=%s",
                    resp.status,
                    url[:40] + "..." if len(url) > 40 else url,
                )
        except Exception as exc:
            log.warning(
                "Drift alert webhook delivery failed: %s (url=%s)",
                exc,
                url[:40] + "..." if len(url) > 40 else url,
            )


# Module-level singleton
drift_alerter = DriftAlerter()
