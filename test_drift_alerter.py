"""Tests for drift detection alerting state machine."""

import json
from unittest.mock import MagicMock, patch

import pytest

from backend.infrastructure.drift_alerter import DriftAlerter


@pytest.fixture
def alerter():
    a = DriftAlerter()
    yield a
    a.reset()


# ---------------------------------------------------------------------------
# State machine transitions
# ---------------------------------------------------------------------------

class TestCheckAndAlert:
    def test_no_alert_when_status_stays_ok(self, alerter):
        flags = {"overall_status": "ok", "active_alerts": [], "flags": {}}
        result = alerter.check_and_alert("tokyo", flags)
        assert result is None

    def test_no_alert_when_status_stays_critical(self, alerter):
        """Repeated critical should only fire once (on transition)."""
        flags = {"overall_status": "critical", "active_alerts": ["mape_alert"], "flags": {}}
        first = alerter.check_and_alert("tokyo", flags)
        assert first is not None  # Fires on first transition (unknown -> critical)

        second = alerter.check_and_alert("tokyo", flags)
        assert second is None  # No alert — already critical

    def test_alert_fires_on_ok_to_critical(self, alerter):
        ok_flags = {"overall_status": "ok", "active_alerts": [], "flags": {}}
        alerter.check_and_alert("tokyo", ok_flags)

        critical_flags = {
            "overall_status": "critical",
            "active_alerts": ["mape_alert", "bias_alert"],
            "flags": {"mape_alert": True, "abs_bias_alert": True},
        }
        result = alerter.check_and_alert("tokyo", critical_flags)
        assert result is not None
        assert result["alert_type"] == "drift_critical"
        assert result["region"] == "tokyo"
        assert result["previous_status"] == "ok"

    def test_alert_fires_on_warning_to_critical(self, alerter):
        warn_flags = {"overall_status": "warning", "active_alerts": ["mape_alert"], "flags": {}}
        alerter.check_and_alert("tokyo", warn_flags)

        critical_flags = {"overall_status": "critical", "active_alerts": ["mape_alert", "bias_alert"], "flags": {}}
        result = alerter.check_and_alert("tokyo", critical_flags)
        assert result is not None
        assert result["previous_status"] == "warning"

    def test_no_alert_on_critical_to_ok(self, alerter):
        """Recovery from critical should NOT fire an alert."""
        critical = {"overall_status": "critical", "active_alerts": [], "flags": {}}
        alerter.check_and_alert("tokyo", critical)

        ok = {"overall_status": "ok", "active_alerts": [], "flags": {}}
        result = alerter.check_and_alert("tokyo", ok)
        assert result is None

    def test_re_alert_after_recovery(self, alerter):
        """critical -> ok -> critical should fire alert again."""
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        ok = {"overall_status": "ok", "active_alerts": [], "flags": {}}

        alerter.check_and_alert("tokyo", critical)  # fires
        alerter.check_and_alert("tokyo", ok)         # no alert
        result = alerter.check_and_alert("tokyo", critical)  # fires again
        assert result is not None
        assert result["previous_status"] == "ok"

    def test_regions_tracked_independently(self, alerter):
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        ok = {"overall_status": "ok", "active_alerts": [], "flags": {}}

        alerter.check_and_alert("tokyo", ok)
        alerter.check_and_alert("osaka", ok)

        r1 = alerter.check_and_alert("tokyo", critical)
        r2 = alerter.check_and_alert("osaka", ok)

        assert r1 is not None
        assert r2 is None


# ---------------------------------------------------------------------------
# Alert history
# ---------------------------------------------------------------------------

class TestAlertHistory:
    def test_history_records_alerts(self, alerter):
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        alerter.check_and_alert("tokyo", critical)

        history = alerter.get_alert_history()
        assert len(history) == 1
        assert history[0]["region"] == "tokyo"

    def test_history_limit(self, alerter):
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        ok = {"overall_status": "ok", "active_alerts": [], "flags": {}}

        for _ in range(5):
            alerter.check_and_alert("tokyo", critical)
            alerter.check_and_alert("tokyo", ok)

        history = alerter.get_alert_history(limit=3)
        assert len(history) == 3

    def test_history_newest_first(self, alerter):
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        ok = {"overall_status": "ok", "active_alerts": [], "flags": {}}

        alerter.check_and_alert("tokyo", critical)
        alerter.check_and_alert("tokyo", ok)
        alerter.check_and_alert("osaka", critical)

        history = alerter.get_alert_history()
        assert history[0]["region"] == "osaka"
        assert history[1]["region"] == "tokyo"


# ---------------------------------------------------------------------------
# Config endpoint
# ---------------------------------------------------------------------------

class TestGetConfig:
    def test_config_when_no_webhook(self, alerter):
        with patch.dict("os.environ", {}, clear=False):
            config = alerter.get_config()
        assert config["webhook_configured"] is False
        assert config["webhook_url_masked"] == ""
        assert config["alert_count"] == 0

    def test_config_masks_webhook_url(self, alerter):
        with patch.dict("os.environ", {"DRIFT_ALERT_WEBHOOK_URL": "https://hooks.slack.com/services/TXXXXXX/BYYYYYYY/abcdefghijklm"}):
            config = alerter.get_config()
        assert config["webhook_configured"] is True
        assert config["webhook_url_masked"].startswith("***")
        assert len(config["webhook_url_masked"]) == 11  # "***" + last 8 chars

    def test_config_tracks_last_alert(self, alerter):
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        alerter.check_and_alert("tokyo", critical)

        config = alerter.get_config()
        assert config["last_alert_at"] is not None
        assert config["alert_count"] == 1


# ---------------------------------------------------------------------------
# Webhook dispatch
# ---------------------------------------------------------------------------

class TestWebhookDispatch:
    def test_webhook_called_when_url_set(self, alerter):
        with patch.dict("os.environ", {"DRIFT_ALERT_WEBHOOK_URL": "https://example.com/hook"}):
            with patch("urllib.request.urlopen") as mock_open:
                mock_resp = MagicMock()
                mock_resp.__enter__ = MagicMock(return_value=mock_resp)
                mock_resp.__exit__ = MagicMock(return_value=False)
                mock_resp.status = 200
                mock_open.return_value = mock_resp

                critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
                alerter.check_and_alert("tokyo", critical)

                mock_open.assert_called_once()
                call_args = mock_open.call_args
                req = call_args[0][0]
                body = json.loads(req.data.decode("utf-8"))
                assert body["alert_type"] == "drift_critical"
                assert body["region"] == "tokyo"

    def test_no_webhook_when_url_not_set(self, alerter):
        with patch.dict("os.environ", {}, clear=False):
            with patch("urllib.request.urlopen") as mock_open:
                critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
                alerter.check_and_alert("tokyo", critical)
                mock_open.assert_not_called()

    def test_webhook_failure_does_not_raise(self, alerter):
        """Webhook failures should be logged but not propagate."""
        with patch.dict("os.environ", {"DRIFT_ALERT_WEBHOOK_URL": "https://example.com/hook"}):
            with patch("urllib.request.urlopen", side_effect=Exception("connection refused")):
                critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
                # Should not raise
                result = alerter.check_and_alert("tokyo", critical)
                assert result is not None


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_clears_state(self, alerter):
        critical = {"overall_status": "critical", "active_alerts": ["a"], "flags": {}}
        alerter.check_and_alert("tokyo", critical)
        assert alerter.get_alert_history()

        alerter.reset()
        assert alerter.get_alert_history() == []
        config = alerter.get_config()
        assert config["alert_count"] == 0
        assert config["last_alert_at"] is None
